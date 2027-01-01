#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

struct Pair {
    int64_t left;
    int64_t right;

    bool operator==(const Pair& other) const {
        return left == other.left && right == other.right;
    }
};

struct PairHash {
    size_t operator()(const Pair& p) const {
        size_t h1 = std::hash<int64_t>{}(p.left);
        size_t h2 = std::hash<int64_t>{}(p.right);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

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

    void rebuildMergeRank();

    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    struct Merge {
        int64_t left;
        int64_t right;
        int64_t result;
    };
    std::unordered_map<Pair, int, PairHash> mergeRank;

    std::vector<Merge> merges;
    std::vector<std::string> tokenBytes;
};