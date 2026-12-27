#include "tokenizer.h"
#include <iostream>

int main()
{
    Tokenizer tokenizer;

    std::string input = "Hello, Arcturus!";

    auto encoded = tokenizer.encode(input, true, true);

    std::cout << "Encoded tokens:\n";

    for (int64_t token : encoded)
    {
        std::cout << token << " ";
    }

    std::cout << "\n\nDecoded text:\n";

    std::cout << tokenizer.decode(encoded) << "\n";

    return 0;
}