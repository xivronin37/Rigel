
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <fstream>
#include <array>
#include <cstdint>

namespace {

struct Node {
    int64_t token;
    int prev = -1;
    int next = -1;
    bool active = true;
};

struct PairInfo {
    std::set<int> occurrences;
    uint64_t version = 0;
};

struct HeapEntry {
    uint64_t frequency;
    Pair pair;
    uint64_t version;
};

struct HeapCompare {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (a.frequency != b.frequency) return a.frequency < b.frequency;
        if (a.pair.left != b.pair.left) return a.pair.left > b.pair.left;
        return a.pair.right > b.pair.right;
    }
};

}

void Tokenizer::train(
    const std::vector<std::string>& documents,
    int64_t targetVocabSize
) {
    if (targetVocabSize != baseVocabSize) {
        throw std::invalid_argument(
            "Rigel 5 requires a base vocabulary of 8192 tokens."
        );
    }

    merges.clear();
    tokenBytes.clear();

    tokenBytes.reserve(targetVocabSize);

    for (int i = 0; i < 256; ++i) {
        tokenBytes.emplace_back(1, static_cast<char>(i));
    }

    std::vector<Node> nodes;

    for (const std::string& document : documents) {
        int previous = -1;

        for (unsigned char byte : document) {
            int current = static_cast<int>(nodes.size());

            nodes.push_back({
                static_cast<int64_t>(byte),
                previous,
                -1,
                true
            });

            if (previous != -1) nodes[previous].next = current;

            previous = current;
        }
    }

    std::unordered_map<Pair, PairInfo, PairHash> pairInfo;

    std::priority_queue<
        HeapEntry,
        std::vector<HeapEntry>,
        HeapCompare
    > heap;

    auto addOccurrence = [&](Pair p, int position) {
        auto& info = pairInfo[p];

        if (info.occurrences.insert(position).second) {
            ++info.version;

            heap.push({
                static_cast<uint64_t>(info.occurrences.size()),
                p,
                info.version
            });
        }
    };

    auto removeOccurrence = [&](Pair p, int position) {
        auto it = pairInfo.find(p);
        if (it == pairInfo.end()) return;

        auto& info = it->second;

        if (info.occurrences.erase(position)) {
            ++info.version;

            if (!info.occurrences.empty()) {
                heap.push({
                    static_cast<uint64_t>(info.occurrences.size()),
                    p,
                    info.version
                });
            }
        }
    };

    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].next != -1) {
            int j = nodes[i].next;

            pairInfo[{nodes[i].token, nodes[j].token}]
                .occurrences.insert(i);
        }
    }

    for (auto& [pair, info] : pairInfo) {
        info.version = 1;

        heap.push({
            static_cast<uint64_t>(info.occurrences.size()),
            pair,
            info.version
        });
    }

    while (static_cast<int64_t>(tokenBytes.size()) < targetVocabSize) {
        while (!heap.empty()) {
            const auto& top = heap.top();
            auto it = pairInfo.find(top.pair);
            if (it != pairInfo.end() &&
                it->second.version == top.version &&
                it->second.occurrences.size() == top.frequency) {
                break;
            }

            heap.pop();
        }

        if (heap.empty()) break;

        HeapEntry best = heap.top();
        heap.pop();

        Pair selected = best.pair;
        std::vector<int> positions(
            pairInfo[selected].occurrences.begin(),
            pairInfo[selected].occurrences.end()
        );

        int64_t newToken = static_cast<int64_t>(tokenBytes.size());
        tokenBytes.push_back(
            tokenBytes[selected.left] + tokenBytes[selected.right]
        );

        merges.push_back({
            selected.left,
            selected.right,
            newToken
        });

        for (int left : positions) {
            if (!nodes[left].active)
                continue;

            int right = nodes[left].next;

            if (right == -1 || !nodes[right].active)
                continue;

            if (nodes[left].token != selected.left ||
                nodes[right].token != selected.right) {
                continue;
            }

            int previous = nodes[left].prev;
            int next = nodes[right].next;

            if (previous != -1) {
                removeOccurrence(
                    {nodes[previous].token, nodes[left].token},
                    previous
                );
            }

            removeOccurrence(
                {nodes[left].token, nodes[right].token},
                left
            );

            if (next != -1) {
                removeOccurrence(
                    {nodes[right].token, nodes[next].token},
                    right
                );
            }

            nodes[left].token = newToken;
            nodes[left].next = next;

            if (next != -1) nodes[next].prev = left;

            nodes[right].active = false;
            nodes[right].prev = -1;
            nodes[right].next = -1;

            if (previous != -1) {
                addOccurrence(
                    {nodes[previous].token, newToken},
                    previous
                );
            }

            if (next != -1) {
                addOccurrence(
                    {newToken, nodes[next].token},
                    left
                );
            }
        }

    }

    if (static_cast<int64_t>(tokenBytes.size()) != targetVocabSize) {
        throw std::runtime_error(
            "Tokenizer training could not reach the requested vocabulary size."
        );
    }
}


std::vector<int64_t> Tokenizer::encode(
    std::string_view text,
    bool addBos,
    bool addEos
) const {
    const size_t n = text.size();
    if (n == 0) {
        std::vector<int64_t> out;
        if (addBos) out.push_back(BOS);
        if (addEos) out.push_back(EOS);
        return out;
    }

    struct Cand {
        int rank;
        int pos;
        bool operator>(const Cand& other) const {
            return rank > other.rank || (rank == other.rank && pos > other.pos);
        }
    };

    thread_local std::vector<int32_t> tok;
    thread_local std::vector<int32_t> prev;
    thread_local std::vector<int32_t> next;
    thread_local std::vector<uint8_t> alive;
    thread_local std::vector<Cand> pqBuf;

    tok.resize(n);
    prev.resize(n);
    next.resize(n);
    alive.assign(n, 1);
    pqBuf.clear();

    for (size_t i = 0; i < n; ++i) {
        tok[i] = static_cast<unsigned char>(text[i]);
        prev[i] = static_cast<int32_t>(i) - 1;
        next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
    }

    auto pushIfValid = [&](int32_t pos) {
        if (pos < 0 || !alive[pos]) return;
        int32_t r = next[pos];
        if (r < 0 || !alive[r]) return;
        auto it = mergeRank.find({tok[pos], tok[r]});
        if (it != mergeRank.end()) {
            pqBuf.push_back(Cand{it->second, pos});
            std::push_heap(pqBuf.begin(), pqBuf.end(), std::greater<Cand>{});
        }
    };

    for (size_t i = 0; i + 1 < n; ++i) {
        auto it = mergeRank.find({tok[i], tok[i + 1]});
        if (it != mergeRank.end()) {
            pqBuf.push_back(Cand{it->second, static_cast<int32_t>(i)});
        }
    }
    std::make_heap(pqBuf.begin(), pqBuf.end(), std::greater<Cand>{});

    while (!pqBuf.empty()) {
        std::pop_heap(pqBuf.begin(), pqBuf.end(), std::greater<Cand>{});
        Cand c = pqBuf.back();
        pqBuf.pop_back();

        int32_t l = c.pos;
        if (!alive[l]) continue;
        int32_t r = next[l];
        if (r < 0 || !alive[r]) continue;

        auto it = mergeRank.find({tok[l], tok[r]});
        if (it == mergeRank.end() || it->second != c.rank) continue;

        tok[l] = static_cast<int32_t>(merges[c.rank].result);
        alive[r] = 0;

        int32_t rr = next[r];
        next[l] = rr;
        if (rr >= 0) prev[rr] = l;

        if (prev[l] >= 0) pushIfValid(prev[l]);
        pushIfValid(l);
    }

    std::vector<int64_t> out;
    out.reserve(n + (addBos ? 1 : 0) + (addEos ? 1 : 0));
    if (addBos) out.push_back(BOS);
    for (int cur = 0; cur != -1; cur = next[cur]) {
        out.push_back(tok[cur]);
    }
    if (addEos) out.push_back(EOS);
    return out;
}


std::string Tokenizer::decode(
    const std::vector<int64_t>& tokens,
    bool skipSpecial
) const {
    std::string text;

    text.reserve(tokens.size() * 4);

    for (int64_t token : tokens) {
        if (token == EOS && skipSpecial) break;

        if (token >= 0 &&
            token < static_cast<int64_t>(tokenBytes.size())) {
            text += tokenBytes[token];
        }
    }

    return text;
}

void Tokenizer::rebuildMergeRank() {
    mergeRank.clear();
    mergeRank.reserve(merges.size());
    for (int i = 0; i < static_cast<int>(merges.size()); ++i) {
        mergeRank[{merges[i].left, merges[i].right}] = i;
    }
}


namespace {

constexpr char BPE_MAGIC[8] = {
    'R', 'I', 'G', 'E', 'L', 'B', 'P', 'E'
};

constexpr uint32_t BPE_VERSION = 1;

void writeU32(std::ofstream& file, uint32_t value) {
    std::array<char, 4> bytes = {
        static_cast<char>(value),
        static_cast<char>(value >> 8),
        static_cast<char>(value >> 16),
        static_cast<char>(value >> 24)
    };

    file.write(bytes.data(), bytes.size());
    if (!file)
        throw std::runtime_error("Failed to write BPE file.");
}

uint32_t readU32(std::ifstream& file) {
    std::array<unsigned char, 4> bytes{};

    file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());

    if (!file)
        throw std::runtime_error("Invalid or truncated BPE file.");

    return static_cast<uint32_t>(bytes[0])
        | (static_cast<uint32_t>(bytes[1]) << 8)
        | (static_cast<uint32_t>(bytes[2]) << 16)
        | (static_cast<uint32_t>(bytes[3]) << 24);
}

} // namespace

void Tokenizer::save(const std::string& path) const {
    if (tokenBytes.size() < byteVocabSize ||
        tokenBytes.size() != vocabSize - 3 ||
        tokenBytes.size() != byteVocabSize + merges.size()) {
        throw std::runtime_error("Tokenizer is not in a valid trained state.");
    }

    std::ofstream file(path, std::ios::binary);

    if (!file)
        throw std::runtime_error("Could not open BPE file for writing.");

    file.write(BPE_MAGIC, sizeof(BPE_MAGIC));
    writeU32(file, BPE_VERSION);
    writeU32(file, static_cast<uint32_t>(tokenBytes.size()));
    writeU32(file, static_cast<uint32_t>(merges.size()));

    for (const Merge& merge : merges) {
        writeU32(file, static_cast<uint32_t>(merge.left));
        writeU32(file, static_cast<uint32_t>(merge.right));
        writeU32(file, static_cast<uint32_t>(merge.result));
    }

    if (!file) throw std::runtime_error("Failed to save BPE tokenizer.");
}

void Tokenizer::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);

    if (!file) throw std::runtime_error("Could not open BPE file.");

    char magic[8]{};
    file.read(magic, sizeof(magic));

    if (!file || !std::equal(
        std::begin(magic),
        std::end(magic),
        std::begin(BPE_MAGIC))) {
        throw std::runtime_error("Invalid BPE file signature.");
    }

    uint32_t version = readU32(file);
    uint32_t savedVocabSize = readU32(file);
    uint32_t mergeCount = readU32(file);

    if (version != BPE_VERSION)
        throw std::runtime_error("Unsupported BPE file version.");

    if (savedVocabSize != byteVocabSize + mergeCount ||
        savedVocabSize != vocabSize - 3) {
        throw std::runtime_error("Invalid BPE vocabulary size.");
    }

    std::vector<Merge> loadedMerges;
    std::vector<std::string> loadedTokenBytes;

    loadedTokenBytes.reserve(savedVocabSize);
    loadedMerges.reserve(mergeCount);

    for (int i = 0; i < byteVocabSize; ++i) {
        loadedTokenBytes.emplace_back(1, static_cast<char>(i));
    }

    for (uint32_t i = 0; i < mergeCount; ++i) {
        uint32_t left = readU32(file);
        uint32_t right = readU32(file);
        uint32_t result = readU32(file);

        uint32_t expectedResult = byteVocabSize + i;

        if (left >= expectedResult ||
            right >= expectedResult ||
            result != expectedResult) {
            throw std::runtime_error("Corrupt BPE merge rule.");
        }

        loadedMerges.push_back({
            static_cast<int64_t>(left),
            static_cast<int64_t>(right),
            static_cast<int64_t>(result)
        });

        loadedTokenBytes.push_back(loadedTokenBytes[left] + loadedTokenBytes[right]);
    }

    merges = std::move(loadedMerges);
    tokenBytes = std::move(loadedTokenBytes);
    rebuildMergeRank();
}
