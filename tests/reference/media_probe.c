#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct score {
    llama_token id;
    float value;
};

static int compare_scores(const void * lhs, const void * rhs) {
    const struct score * a = lhs;
    const struct score * b = rhs;
    if (a->value != b->value) {
        return a->value > b->value ? -1 : 1;
    }
    return (a->id > b->id) - (a->id < b->id);
}

static bool set_embedding_position(struct llama_batch_ext * batch, int index, llama_pos * position) {
    if (index < 0 || !llama_batch_ext_set_pos(batch, index, position) ||
            !llama_batch_ext_set_output_embd(batch, index, true)) return false;
    ++*position;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        return 2;
    }
    const int context = atoi(argv[4]);
    const int steps = atoi(argv[5]);
    const bool embeddings = steps == 0;
    const int media_count = argc - 6;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = context;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (embeddings) {
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    }
    struct llama_context * decoder = llama_init_from_model(model, cp);

    struct mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.n_threads = 1;
    vp.warmup = false;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_context * media = mtmd_init_from_file(argv[2], model, vp);
    if (!decoder || !media) return 1;

    mtmd_bitmap ** bitmaps = calloc(media_count, sizeof(*bitmaps));
    mtmd_helper_video ** videos = calloc(media_count, sizeof(*videos));
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    struct score * scores = malloc(vocab_size * sizeof(*scores));
    if (!bitmaps || !videos || !scores) return 1;
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    const char * fps = getenv("LLAMA_V_REFERENCE_VIDEO_FPS");
    const char * interval = getenv("LLAMA_V_REFERENCE_VIDEO_TIMESTAMP_MS");
    if (fps) opt.video_params.fps_target = strtof(fps, NULL);
    if (interval) opt.video_params.timestamp_interval_ms = strtoll(interval, NULL, 10);
    for (int i = 0; i < media_count; ++i) {
        const struct mtmd_helper_bitmap_wrapper input = mtmd_helper_bitmap_init_from_file(
            media, argv[6 + i], false, opt);
        if (!input.bitmap) return 1;
        bitmaps[i] = input.bitmap;
        videos[i] = input.video_ctx;
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const struct mtmd_input_text prompt = { argv[3], strlen(argv[3]), true, true };
    if (mtmd_tokenize(media, chunks, &prompt, (const mtmd_bitmap * const *)bitmaps, media_count)) return 1;
    printf("{\"vocabulary_size\":%d,\"chunks\":[", vocab_size);
    const size_t count = mtmd_input_chunks_size(chunks);
    struct llama_batch_ext * batch = embeddings ? llama_batch_ext_init(decoder) : NULL;
    float ** projected = embeddings ? calloc(count, sizeof(*projected)) : NULL;
    if (embeddings && (!batch || !projected)) return 1;
    int32_t n_past = 0;
    for (size_t i = 0; i < count; ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (i) putchar(',');
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
            fputs("{\"tokens\":[", stdout);
            for (size_t j = 0; j < n; ++j) {
                printf("%s%d", j ? "," : "", tokens[j]);
                if (embeddings && !set_embedding_position(batch, llama_batch_ext_add_token(batch, 0, tokens[j]), &n_past)) return 1;
            }
            fputs("]}", stdout);
        } else {
            if (mtmd_encode_chunk(media, chunk)) return 1;
            const size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
            const size_t dim = llama_model_n_embd_inp(model);
            const float * values = mtmd_get_output_embd(media);
            if (!values) return 1;
            if (embeddings) {
                projected[i] = malloc(rows * dim * sizeof(float));
                if (!projected[i]) return 1;
                memcpy(projected[i], values, rows * dim * sizeof(float));
                for (size_t j = 0; j < rows; ++j) {
                    struct llama_embd row = { projected[i] + j * dim, 1, dim };
                    if (!set_embedding_position(batch, llama_batch_ext_add_embd(batch, 0, row), &n_past)) return 1;
                }
            }
            printf("{\"rows\":%zu,\"width\":%zu,\"embedding\":[", rows, dim);
            for (size_t j = 0; j < rows * dim; ++j) {
                if (!isfinite(values[j])) return 1;
                printf("%s%.9g", j ? "," : "", values[j]);
            }
            fputs("]}", stdout);
        }
    }
    if (embeddings) {
        if (llama_process(decoder, LLAMA_PROCESS_TYPE_ENCODE, batch)) return 1;
    } else if (mtmd_helper_eval_chunks(media, decoder, chunks, 0, 0, context, true, &n_past)) return 1;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    fputs("],\"eog\":[", stdout);
    int eog_count = 0;
    for (int id = 0; id < vocab_size; ++id) {
        if (llama_vocab_is_eog(vocab, id)) printf("%s%d", eog_count++ ? "," : "", id);
    }
    if (embeddings) {
        const float * values = llama_get_embeddings_seq(decoder, 0);
        const int dim = llama_model_n_embd_out(model);
        if (!values) return 1;
        printf("],\"positions\":%d,\"embedding\":[", n_past);
        for (int j = 0; j < dim; ++j) {
            if (!isfinite(values[j])) return 1;
            printf("%s%.9g", j ? "," : "", values[j]);
        }
        llama_batch_ext_free(batch);
        for (size_t i = 0; i < count; ++i) free(projected[i]);
        free(projected);
    } else printf("],\"positions\":%d,\"frames\":[", n_past);
    for (int step = 0; step < steps; ++step) {
        const float * logits = llama_get_logits_ith(decoder, -1);
        if (!logits) return 1;
        for (int id = 0; id < vocab_size; ++id) {
            if (!isfinite(logits[id])) return 1;
            scores[id] = (struct score){ id, logits[id] };
        }
        qsort(scores, vocab_size, sizeof(*scores), compare_scores);
        llama_token next = scores[0].id;
        printf("%s{\"next\":%d,\"scores\":[", step ? "," : "", next);
        for (int i = 0; i < 16 && i < vocab_size; ++i) {
            printf("%s{\"id\":%d,\"logit\":%.9g}", i ? "," : "", scores[i].id, scores[i].value);
        }
        fputs("]}", stdout);
        if (llama_vocab_is_eog(vocab, next) || step + 1 == steps) break;
        if (llama_decode(decoder, llama_batch_get_one(&next, 1))) return 1;
    }
    puts("]}");
    mtmd_input_chunks_free(chunks);
    for (int i = 0; i < media_count; ++i) {
        mtmd_bitmap_free(bitmaps[i]);
        if (videos[i]) mtmd_helper_video_free(videos[i]);
    }
    free(bitmaps);
    free(videos);
    free(scores);
    mtmd_free(media);
    llama_free(decoder);
    llama_model_free(model);
    llama_backend_free();
}
