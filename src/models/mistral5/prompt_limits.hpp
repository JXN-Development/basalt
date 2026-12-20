// src/models/mistral5/prompt_limits.hpp - where a Mistral 5 prompt read leaves the decode windows for the prompt path.
#pragma once

#include <limits>

namespace basalt::models::mistral5 {

/// Keep the prompt path stable across placement changes. Chunks and windows round differently.
constexpr int kPromptChunkFrom = 320;

/// The rows from which a prompt read runs as chunks rather than windows. The expert placement is part of the call so
/// the independence is explicit: all experts on the main card and experts off it take the same prompt path.
constexpr int prompt_chunk_from(bool off_card) {
    (void) off_card;
    return kPromptChunkFrom;
}

/// The prompt path reads beside decode windows below this many rows (`beside_ok`: every expert is on the main card).
constexpr int prompt_beside_limit(bool beside_ok, bool off_card) {
    return beside_ok ? prompt_chunk_from(off_card) + 1 : std::numeric_limits<int>::max();
}

}  // namespace basalt::models::mistral5
