#include <llmintent.hpp>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <regex>
#include <set>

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
    auto result = call_tool("li_compile", R"({"text":"I hear a song \u266b"})");
    check(result.find("auditory") != std::string::npos);
    try { Model missing("no-such-model"); return 5; } catch (const std::runtime_error&) {}
    try { call_tool("li_unknown"); return 6; } catch (const std::runtime_error&) {}
    const char* path = argc > 1 ? argv[1] : std::getenv("LLMINTENT_TEST_MODEL");
    if (path) {
        Model model(path, argc > 2 ? argv[2] : "cpu");
        const auto catalogue = call_tool("li_mcp_catalog");
        const std::regex identifier("li_[a-z_]+");
        std::set<std::string> tools;
        for (std::sregex_iterator i(catalogue.begin(), catalogue.end(), identifier), end; i != end; ++i)
            tools.insert(i->str());
        check(tools.size() == 52);
        for (const auto& tool : tools) {
            const auto report = model.call_tool(tool,
                R"({"text":"I want to hear a song and write music","state":[1,2],"weights":[1,2],"request":{"token_ids":[1,2]}})");
            check(!report.empty() && report != "null");
        }
        const auto control = model.call_tool("li_transplant",
            R"({"clean":[1,2,3],"corrupt":[3,2,1],"sites":[{"layer":0,"site":"z","head":0}]})");
        check(control.find("\"identity_delta\":0.0") != std::string::npos);
        std::cout << model.info() << "\n";
        check(model.generate({1,2}, 2).find("generated_ids") != std::string::npos);
        try { model.run("{"); return 7; } catch (const std::runtime_error&) {}
        const auto test = model.run(R"({"token_ids":[1,2],"edits":[{"op":"ablate","at":{"layer":0,"site":"z","head":0}}]})");
        check(test.find("\"edits_applied\":1") != std::string::npos);
        std::cout << model.info() << "\n";
    }
    std::cout << "C++17 checks passed\n";
}
