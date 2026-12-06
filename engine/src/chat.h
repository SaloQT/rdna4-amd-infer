/* chat.h -- the Qwen3.8 chat template (as the GGUF's tokenizer.chat_template
 * renders it with Hugging Face transformers), without images, and the
 * parser of the model's tool calls (<tool_call><function=..>...). */
#ifndef IE_CHAT_H
#define IE_CHAT_H

#include <stddef.h>

#include "json.h"

/* The rendered prompt: the whole text, and its parts. A part is plain text
 * (tokenized without control tokens), a control token, an image slot, or
 * template markup (SEG_CTRL: text tokenized with its control tokens). */
enum { SEG_TEXT = 0, SEG_IM_START = 1, SEG_IM_END = 2, SEG_IMG = 3, SEG_CTRL = 4 };
typedef struct {
  int kind;
  size_t off, n; /* SEG_TEXT: text.p[off .. off + n); SEG_IMG: off = index into imgs[] */
} chat_seg;

typedef struct {
  const char *url; /* points into the request JSON tree (data:... or file://...) */
  size_t len;
} chat_img;

typedef struct {
  sbuf text; /* the whole prompt, control tokens written as "<|im_start|>" and "<|im_end|>" */
  chat_seg *seg;
  size_t n_seg, cap;
  chat_img *imgs;
  size_t n_imgs, cap_imgs;
  size_t tools_end; /* byte position before the tool list closes, zero if absent */
  int exact;        /* every part is tokenized on its own (adjacent text parts are not joined): chat_render_qwen4 */
} chat_prompt;

/* Qwen4 (qwen4exp): the model's own chat encoder (encoding_qwen4.py of the
 * Hugging Face repo), not its Jinja template, so the ids are the ones it was
 * trained on. Template markup is SEG_CTRL, message data SEG_TEXT, each part
 * tokenized on its own. A system turn "Reasoning effort is set to E." comes
 * first and carries the tools; tool results get their own turn, in the order
 * of the previous assistant's tool calls when every tool_call_id matches one.
 * effort: xhigh, high, low or off (chat_qwen4_effort). Text content only. */
int chat_render_qwen4(const jval *messages, const jval *tools, const char *effort, chat_prompt *p, char *err, size_t errn);
int chat_render_qwen4_vis(const jval *messages, const jval *tools, const char *effort, int allow_images, chat_prompt *p, char *err, size_t errn);
/* think: enable_thinking; e: the requested reasoning effort, or NULL. The
 * encoder's own efforts pass through; medium -> high, minimal -> low, max ->
 * xhigh, none -> off; NULL -> high; no thinking -> off. */
const char *chat_qwen4_effort(int think, const char *e);

/* flint (Recursive): its chat template (tokenizer.chat_template of the
 * model; reasoning effort and enable_thinking do not exist there: the model
 * decides whether it reasons). One SEG_TEXT part: the whole text is
 * tokenized WITH the control tokens (as Hugging Face tokenizes the rendered
 * string; the template escapes them in user, system and tool texts). */
int chat_render_flint(const jval *messages, const jval *tools, chat_prompt *p, char *err, size_t errn);
/* flint's tool calls: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>
 * (otherwise as chat_tool_calls) */
int chat_tool_calls_flint(const char *s, size_t n, const jval *tools, const char *id_prefix, sbuf *out);

/* messages: the request's array; tools: its "tools" array or NULL. think:
 * enable_thinking; effort: reasoning_effort (xhigh, medium, low). 0 and a
 * message in err if the request is not valid. */
int chat_render(const jval *messages, const jval *tools, int think, const char *effort, chat_prompt *p, char *err, size_t errn);
int chat_render_vis(const jval *messages, const jval *tools, int think, const char *effort, int allow_images, chat_prompt *p, char *err, size_t errn);
/* MiMo v2.6 (its own template on qwen35; ie-serve picks it from the
 * model's tokenizer.chat_template). think 0: "<think></think>" after the
 * generation prompt; 1: nothing (the model opens <think> itself). Tool
 * calls in the answer: chat_tool_calls. */
int chat_render_mimo(const jval *messages, const jval *tools, int think, chat_prompt *p, char *err, size_t errn);
void chat_prompt_free(chat_prompt *p);

/* v as Python's json.dumps(v, ensure_ascii=False) writes it (the template's
 * tojson): separators ", " and ": ", keys in the given order, numbers as
 * written in the request. */
void py_json(sbuf *b, const jval *v);

/* Parse the tool calls in s[0 .. n) (the text from the first "<tool_call>").
 * out gets a JSON array of OpenAI tool calls {"id","type","function":{
 * "name","arguments"}}; id_prefix makes the ids. Parameter values become
 * JSON by the tool's schema (tools: the request's array; NULL: strings).
 * Returns the number of calls (0: not valid, out unchanged). */
int chat_tool_calls(const char *s, size_t n, const jval *tools, const char *id_prefix, sbuf *out);
/* the schema type of parameter key of tool name, as chat_tool_calls uses it ("" if not known) */
const char *chat_param_type(const jval *tools, const char *name, size_t nn, const char *key, size_t kn);

#endif
