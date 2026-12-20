#include <llmintent.hpp>
#include <cmath>
#include <iostream>
#include <limits>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("LLMIntent numerical check failed");
}

int main(int argc, char** argv) {
    using namespace llmintent;
    check(li_abi_version() == 1);
    const Row x{1, 2}, w{1, 0, 0, 1};
    check(summarize_logits(readout(x, w)).top_index == 1);
    auto edited = patch(x, {4, 5}, {0});
    check(summarize_logits(readout(edited, w)).top_index == 0);
    check(edited == Row{4, 2} && x == Row{1, 2});
    check(ablate(x, {1, 1}) == Row{1, 0});
    check(steer(x, {0, -1}, 2) == Row{1, 0});
    check(project_out(x, {1, 0}) == Row{0, 2});
    check(std::abs(sso_score(-3, 1) - .5) < 1e-12);
    check(std::abs(entropy({.5, .5}) - std::log(2.)) < 1e-12);
    check(kl_divergence({.3, .7}, {.3, .7}) == 0);
    check(cosine_intensity({1, 0}, {-1, 0}) == 1);
    check(summarize_logits({-1e5, 1e5}).probability == 1);
    try { ablate(x, {2}); return 1; } catch (const std::out_of_range&) {}
    try { steer(x, {1}); return 2; } catch (const std::invalid_argument&) {}
    try { entropy({1.2, -.2}); return 3; } catch (const std::domain_error&) {}
    try { summarize_logits({std::numeric_limits<double>::infinity()}); return 4; }
    catch (const std::domain_error&) {}
    if (argc > 1) {
        auto result = call_tool(argv[1], "li_compile", R"({"text":"I hear a song \u266b"})");
        check(result.find("auditory") != std::string::npos);
        std::cout << "Python bridge passed\n";
    }
    std::cout << "C++17 checks passed\n";
}
