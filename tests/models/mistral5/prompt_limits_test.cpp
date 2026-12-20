// tests/models/mistral5/prompt_limits_test.cpp - Mistral 5's prompt-path threshold stays fixed across expert placement:
// a prompt tail read as decode windows on one placement and as a prompt chunk on another rounds differently, so a
// placement optimization must not move the threshold.
#include "models/mistral5/prompt_limits.hpp"

#include <cstdio>
#include <limits>

using basalt::models::mistral5::kPromptChunkFrom;
using basalt::models::mistral5::prompt_beside_limit;
using basalt::models::mistral5::prompt_chunk_from;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    check(kPromptChunkFrom == 320, "the prompt-path threshold is 320 rows");
    for (int placement_index = 0; placement_index < 2; ++placement_index) {
        const bool off_card = placement_index == 1;
        const char* placement = off_card ? "experts off the main card" : "all experts on the main card";
        char what[160];
        std::snprintf(what, sizeof what, "%s: chunk_from() is 320", placement);
        check(prompt_chunk_from(off_card) == 320, what);
        std::snprintf(what, sizeof what, "%s: prefill_beside_rows() is 321 when beside is allowed", placement);
        check(prompt_beside_limit(true, off_card) == 321, what);
        std::snprintf(what, sizeof what, "%s: prefill_beside_rows() is INT_MAX when beside is refused", placement);
        check(prompt_beside_limit(false, off_card) == std::numeric_limits<int>::max(), what);
        std::snprintf(what, sizeof what, "%s: a 33-row suffix stays on the decode-window path", placement);
        check(33 <= prompt_chunk_from(off_card), what);
        std::snprintf(what, sizeof what, "%s: a 320-row piece stays on the decode-window path", placement);
        check(320 <= prompt_chunk_from(off_card), what);
        std::snprintf(what, sizeof what, "%s: a 321-row piece takes the prompt-chunk path", placement);
        check(321 > prompt_chunk_from(off_card), what);
    }
    if (failures == 0) std::printf("prompt_limits_test ok\n");
    return failures == 0 ? 0 : 1;
}
