/* RSI v2 standalone kernel includes (one #include "rsi/<kernel>.inc" per line).
 * Included at the end of engine/kernels/ie_kernels.c outside IE_MEGA.
 */
#include "rsi/ie_moe_sort_v3.inc"
#include "rsi/ie_df_qkv_v2_f16_hp.inc"
#include "rsi/ie_gemv_q8q8_xt16_k64_rsi1.inc"
#include "rsi/ie_df_attn_wmma_f16_db.inc"
#include "rsi/ie_ple_conv_rsi.inc"
#include "rsi/ie_hc_fused.inc"
#include "rsi/ie_gexp_dnl_abyss.inc"
#include "rsi/ie_attn_ver_xt8.inc"
#include "rsi/ie_df_batch.inc"
#include "rsi/ie_gemv_q4k_xt16.inc"
