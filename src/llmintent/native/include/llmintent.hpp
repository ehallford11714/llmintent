#pragma once
#include "llmintent.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace llmintent {
using Row = std::vector<double>;
using Indices = std::vector<std::size_t>;
using Summary = li_summary;

namespace detail {
inline li_span span(const Row& x) { return {x.data(), x.size()}; }
inline void check(int32_t rc) {
    switch (rc) {
        case LI_OK: return;
        case LI_SHAPE: throw std::invalid_argument("empty or incompatible dimensions");
        case LI_NONFINITE: throw std::domain_error("non-finite value");
        case LI_PROBABILITY: throw std::domain_error("expected normalized probabilities");
        case LI_INDEX: throw std::out_of_range("feature index out of range");
        default: throw std::runtime_error("LLMIntent error " + std::to_string(rc));
    }
}
} // namespace detail

inline double sso_score(double a, double b) {
    double result;
    detail::check(li_sso_score(a, b, &result));
    return result;
}
inline double entropy(const Row& x) {
    double result;
    detail::check(li_entropy(detail::span(x), &result));
    return result;
}
inline double kl_divergence(const Row& p, const Row& q) {
    double result;
    detail::check(li_kl_divergence(detail::span(p), detail::span(q), &result));
    return result;
}
inline double cosine_intensity(const Row& x, const Row& pole) {
    double result;
    detail::check(li_cosine_intensity(detail::span(x), detail::span(pole), &result));
    return result;
}
inline Summary summarize_logits(const Row& x) {
    Summary result;
    detail::check(li_summarize_logits(detail::span(x), &result));
    return result;
}
inline Row readout(const Row& x, const Row& weights) {
    Row out(x.empty() ? 0 : weights.size() / x.size());
    detail::check(li_readout(detail::span(x), detail::span(weights), out.data(), out.size()));
    return out;
}
inline Row steer(const Row& x, const Row& direction, double coefficient = 1.0) {
    Row out(x.size());
    detail::check(li_steer(detail::span(x), detail::span(direction), coefficient, out.data(), out.size()));
    return out;
}
inline Row project_out(const Row& x, const Row& direction) {
    Row out(x.size());
    detail::check(li_project_out(detail::span(x), detail::span(direction), out.data(), out.size()));
    return out;
}
inline Row patch(const Row& x, const Row& donor, const Indices& ids) {
    Row out(x.size());
    const auto d = detail::span(donor);
    detail::check(li_patch(detail::span(x), &d, ids.data(), ids.size(), out.data(), out.size()));
    return out;
}
inline Row ablate(const Row& x, const Indices& ids) {
    Row out(x.size());
    detail::check(li_patch(detail::span(x), nullptr, ids.data(), ids.size(), out.data(), out.size()));
    return out;
}
inline std::string call_tool(const std::string& python, const std::string& name,
                             const std::string& arguments = "{}") {
    for (const auto* s : {&python, &name, &arguments})
        if (s->find('\0') != std::string::npos) throw std::invalid_argument("embedded NUL");
    char* raw = nullptr;
    const auto rc = li_call_tool(python.c_str(), name.c_str(), arguments.c_str(), &raw);
    std::unique_ptr<char, decltype(&li_string_free)> text(raw, li_string_free);
    if (rc != LI_OK) throw std::runtime_error(raw ? raw : "LLMIntent tool call failed");
    return std::string(text.get());
}
} // namespace llmintent
