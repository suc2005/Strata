// CPU helper. Each input is a byte count, newline and that many UTF-8 bytes.
#include "nc_tekken.hpp"
#include <iostream>

using namespace strata::nemochonk;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    NcGgufDir dir;
    TekkenTokenizer tok;
    std::string error;
    if (!dir.open(argv[1], error) || !tok.load_from_gguf(dir, error)) {
        std::cerr << error << '\n';
        return 1;
    }
    size_t n;
    while (std::cin >> n) {
        if (n > 4000000 || std::cin.get() != '\n') return 2;
        TekkenTokenizer::ChatMessage msg;
        msg.role = "user";
        msg.content.resize(n);
        if (!std::cin.read(msg.content.data(), n)) return 2;
        const auto ids = tok.encode_chat_v15_messages({msg}, "none", "");
        if (ids.size() != tok.encode_plain(msg.content).size() + 5) return 3;
        for (auto id : ids) std::cout << id << ' ';
        std::cout << std::endl;
    }
    return std::cin.eof() ? 0 : 2;
}
