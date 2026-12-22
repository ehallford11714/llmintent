#ifndef LLMINTENT_H
#define LLMINTENT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 1. All lengths count elements. Inputs are borrowed during the call.
 * Supply readable aligned input and disjoint, writable, aligned output.
 * Vector outputs must have exactly the result length. */
typedef struct { const double *data; size_t len; } li_span;
typedef struct { size_t top_index; double probability, entropy; } li_summary;
enum li_status {
    LI_OK = 0, LI_SHAPE = 1, LI_NONFINITE = 2, LI_PROBABILITY = 3,
    LI_INDEX = 4, LI_POINTER = 5, LI_BRIDGE = 6, LI_INTERNAL = 7
};
uint32_t li_abi_version(void);
int32_t li_sso_score(double semantic, double structural, double *out);
int32_t li_entropy(li_span p, double *out);
int32_t li_kl_divergence(li_span p, li_span q, double *out);
int32_t li_cosine_intensity(li_span x, li_span pole, double *out);
int32_t li_summarize_logits(li_span logits, li_summary *out);
int32_t li_readout(li_span x, li_span weights, double *out, size_t n);
int32_t li_steer(li_span x, li_span direction, double coefficient, double *out, size_t n);
int32_t li_project_out(li_span x, li_span direction, double *out, size_t n);
/* A null donor selects zero ablation. Indices are zero based. */
int32_t li_patch(li_span x, const li_span *donor, const size_t *indices,
                 size_t count, double *out, size_t n);
/* NUL-terminated UTF-8 strings. Release result or error once with li_string_free. */
int32_t li_native_tool(const char *tool, const char *arguments, char **out);
/* ABI 1 compatibility. The first argument is ignored. */
int32_t li_call_tool(const char *reserved, const char *tool, const char *arguments, char **out);
typedef struct li_model li_model;
/* Call li_model_free exactly once after all calls have completed.
 * Concurrent runs on a single live handle are serialized. */
int32_t li_model_open(const char *directory, const char *device, li_model **model, char **error);
int32_t li_model_run(const li_model *model, const char *request, char **out);
int32_t li_model_tool(const li_model *model, const char *name, const char *arguments, char **out);
void li_model_free(li_model *model);
void li_string_free(char *result);
#ifdef __cplusplus
}
#endif
#endif
