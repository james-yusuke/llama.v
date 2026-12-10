#include "json.h"
#include "json-schema-to-grammar.h"

#include <exception>
#include <iostream>

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        std::cout << json_schema_to_grammar(common_json::parse(argv[1]), true);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
