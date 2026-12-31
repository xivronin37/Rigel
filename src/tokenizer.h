#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer {
public:
    static constexpr int64_t byteVocabSize = 256;
    static constexpr int64_t baseVocabSize = 8192;
    static constexpr int64_t vocabSize = baseVocabSize + 3;

    static constexpr int64_t BOS = baseVocabSize;
    static constexpr int64_t EOS = baseVocabSize + 1;
    static constexpr int64_t PAD = baseVocabSize + 2;

    std::vector<int64_t> encode(
        std::string_view text,
        bool addBos = true,
        bool addEos = false
    ) const;

    std::string decode(
        const std::vector<int64_t>& tokens,
        bool skipSpecial = true
    ) const;

    void train(
        const std::vector<std::string>& documents,
        int64_t targetVocabSize = baseVocabSize
    );

    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    struct Merge {
        int64_t left;
        int64_t right;
        int64_t result;
    };

    std::vector<Merge> merges;
    std::vector<std::string> tokenBytes;
};