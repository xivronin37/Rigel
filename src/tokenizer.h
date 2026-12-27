#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer {
public:
    static constexpr int64_t byteVocabSize = 256;
    static constexpr int64_t vocabSize = 4099;

    static constexpr int64_t BOS = 4096;
    static constexpr int64_t EOS = 4097;
    static constexpr int64_t PAD = 4098;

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
        int64_t targetVocabSize = 4096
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