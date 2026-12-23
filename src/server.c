#define _POSIX_C_SOURCE 200809L
#include "server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* ==================== Minimal Embedded Grid UI ==================== */
static const char INDEX_HTML[] =
"<!doctype html>\n"
"<html lang=\"en\">\n"
"<head>\n"
"<meta charset=\"utf-8\">\n"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
"<title>mali-llm</title>\n"
"<style>\n"
":root{--bg:#f7f7f5;--panel:#ffffff;--code:#f0f0ec;--ink:#141413;--muted:#636360;--line:#d4d4cf;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;--sans:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}\n"
"*{box-sizing:border-box;margin:0;padding:0}\n"
"html,body{height:100%;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.5}\n"
".shell{display:grid;grid-template-rows:auto auto 1fr auto;height:100dvh;max-width:960px;margin:0 auto;border-left:1px solid var(--line);border-right:1px solid var(--line);background:var(--panel)}\n"
"header{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 16px;border-bottom:1px solid var(--line);font-family:var(--mono);font-size:12px}\n"
"header .title{font-weight:700;letter-spacing:.04em;text-transform:uppercase;white-space:nowrap}\n"
"header .meta{color:var(--muted);text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n"
".metrics{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid var(--line);font-family:var(--mono);font-size:12px;background:var(--bg)}\n"
".cell{padding:8px 12px;border-right:1px solid var(--line)}\n"
".cell:last-child{border-right:none}\n"
".cell .k{display:block;font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}\n"
".cell .v{font-weight:700;font-size:13px}\n"
"#chat{overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}\n"
".msg{border:1px solid var(--line);padding:10px 12px;background:var(--panel)}\n"
".msg.user{background:var(--bg)}\n"
".msg .role{font-family:var(--mono);font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:4px;letter-spacing:.04em}\n"
".msg .body{white-space:pre-wrap;word-break:break-word}\n"
".msg .body code{font-family:var(--mono);font-size:12.5px;background:var(--code);border:1px solid var(--line);padding:1px 4px}\n"
".msg .body pre{margin:8px 0;padding:10px;background:var(--code);border:1px solid var(--line);overflow-x:auto;white-space:pre}\n"
".msg .body pre code{border:none;padding:0;background:transparent;font-size:12px}\n"
".msg details{margin-bottom:8px;border:1px solid var(--line);padding:6px 8px;background:var(--bg);font-size:12px;color:var(--muted)}\n"
".msg summary{cursor:pointer;font-family:var(--mono);font-size:11px;text-transform:uppercase}\n"
".msg .tbody{white-space:pre-wrap;word-break:break-word;margin-top:4px}\n"
"footer{border-top:1px solid var(--line);padding:12px 16px;background:var(--bg);display:grid;gap:8px}\n"
".controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-family:var(--mono);font-size:12px;color:var(--muted)}\n"
".controls label{display:inline-flex;align-items:center;gap:4px}\n"
".controls input[type=number]{width:64px;padding:3px 5px;border:1px solid var(--line);background:var(--panel);font-family:var(--mono);font-size:12px;color:var(--ink)}\n"
".composer{display:grid;grid-template-columns:1fr auto auto;gap:8px;align-items:stretch}\n"
"textarea{resize:none;min-height:56px;max-height:160px;padding:10px 12px;border:1px solid var(--line);background:var(--panel);font-family:var(--sans);font-size:14px;line-height:1.45;color:var(--ink)}\n"
"textarea:focus{outline:1px solid var(--ink)}\n"
"button{padding:0 14px;min-height:56px;border:1px solid var(--ink);background:var(--ink);color:var(--panel);font-family:var(--mono);font-size:12px;text-transform:uppercase;letter-spacing:.04em;cursor:pointer}\n"
"button.sec{background:var(--panel);color:var(--ink);border-color:var(--line)}\n"
"button:disabled{opacity:.4;cursor:not-allowed}\n"
"@media(max-width:600px){.metrics{grid-template-columns:repeat(2,1fr)}.cell:nth-child(2){border-right:none}.cell:nth-child(1),.cell:nth-child(2){border-bottom:1px solid var(--line)}header{flex-direction:column;align-items:flex-start}}\n"
"</style>\n"
"</head>\n"
"<body>\n"
"<div class=\"shell\">\n"
"  <header>\n"
"    <span class=\"title\">mali-llm</span>\n"
"    <span class=\"meta\" id=\"hw\">loading...</span>\n"
"  </header>\n"
"  <div class=\"metrics\">\n"
"    <div class=\"cell\"><span class=\"k\">Read (Prefill)</span><span class=\"v\" id=\"m-read\">-- tok/s</span></div>\n"
"    <div class=\"cell\"><span class=\"k\">Write (Decode)</span><span class=\"v\" id=\"m-write\">-- tok/s</span></div>\n"
"    <div class=\"cell\"><span class=\"k\">Tokens (In/Out)</span><span class=\"v\" id=\"m-tok\">0 / 0</span></div>\n"
"    <div class=\"cell\"><span class=\"k\">Status</span><span class=\"v\" id=\"m-stat\">READY</span></div>\n"
"  </div>\n"
"  <main id=\"chat\"></main>\n"
"  <footer>\n"
"    <div class=\"controls\">\n"
"      <label><input type=\"checkbox\" id=\"think\" checked> think</label>\n"
"      <label>temp <input type=\"number\" id=\"temp\" value=\"0.6\" step=\"0.1\" min=\"0\" max=\"2\"></label>\n"
"      <label>top_p <input type=\"number\" id=\"topp\" value=\"0.95\" step=\"0.05\" min=\"0.1\" max=\"1\"></label>\n"
"      <label>max_tok <input type=\"number\" id=\"maxtok\" value=\"512\" step=\"64\" min=\"16\" max=\"4096\"></label>\n"
"    </div>\n"
"    <div class=\"composer\">\n"
"      <textarea id=\"inp\" rows=\"2\" placeholder=\"Message mali-llm...\"></textarea>\n"
"      <button id=\"send\">Send</button>\n"
"      <button id=\"clear\" class=\"sec\">Clear</button>\n"
"    </div>\n"
"  </footer>\n"
"</div>\n"
"<script>\n"
"const chat=document.getElementById('chat'),inp=document.getElementById('inp'),sendBtn=document.getElementById('send'),clearBtn=document.getElementById('clear'),thinkBox=document.getElementById('think');\n"
"const mRead=document.getElementById('m-read'),mWrite=document.getElementById('m-write'),mTok=document.getElementById('m-tok'),mStat=document.getElementById('m-stat'),hw=document.getElementById('hw');\n"
"let history=[],ctrl=null,promptTok=0,isMoe=false;\n"
"function loadHealth(){fetch('/health',{cache:'no-store'}).then(r=>r.json()).then(d=>{isMoe=(d.expert_hit_rate!==undefined);let s=`${d.model} | ${d.device}${d.sdot?' (SDOT)':''} | L${d.layers} D${d.dim} | ${(d.gpu_mb||0).toFixed(1)} MB`;if(isMoe){s+=` | hit ${(d.expert_hit_rate*100).toFixed(1)}% | cache ${(d.cache_mb||0).toFixed(0)} MB`;}hw.textContent=s;});}\n"
"loadHealth();\n"
"function escHtml(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;');}\n"
"function fmtInline(s){return escHtml(s).replace(/`([^`\\n]+)`/g,'<code>$1</code>').replace(/\\*\\*([^\\*\\n]+)\\*\\*/g,'<strong>$1</strong>');}\n"
"function fmtMd(raw){\n"
"  const parts=raw.split(/```([a-zA-Z0-9_+-]*)[ \\t]*\\n?/);\n"
"  let out='';\n"
"  for(let i=0;i<parts.length;i++){\n"
"    if(i%2===0){out+=fmtInline(parts[i]);}\n"
"    else{const code=parts[i+1]||'';out+='<pre><code>'+escHtml(code.replace(/\\n$/,''))+'</code></pre>';i++;}\n"
"  }\n"
"  return out;\n"
"}\n"
"function addMsg(role,text){\n"
"  const el=document.createElement('div');el.className='msg '+role;\n"
"  el.innerHTML='<div class=\"role\">'+role+'</div><div class=\"body\"></div>';\n"
"  const body=el.querySelector('.body');body.textContent=text;chat.appendChild(el);chat.scrollTop=chat.scrollHeight;return el;\n"
"}\n"
"function renderAssistant(el,raw){\n"
"  const body=el.querySelector('.body');\n"
"  const s=raw.indexOf('<think>'),e=raw.indexOf('</think>');\n"
"  if(s===0){\n"
"    const thinkTxt=e>=0?raw.slice(7,e).trim():raw.slice(7).trim();\n"
"    const ansTxt=e>=0?raw.slice(e+8).replace(/^\\s+/,''):'';\n"
"    let det=el.querySelector('details');\n"
"    if(!det){det=document.createElement('details');det.open=(e<0);det.innerHTML='<summary>thinking</summary><div class=\"tbody\"></div>';el.insertBefore(det,body);}\n"
"    det.querySelector('.tbody').textContent=thinkTxt;\n"
"    if(e>=0&&det.dataset.closed!=='1'){det.open=false;det.dataset.closed='1';}\n"
"    body.innerHTML=fmtMd(ansTxt);\n"
"  }else{body.innerHTML=fmtMd(raw);}\n"
"  chat.scrollTop=chat.scrollHeight;\n"
"}\n"
"async function run(){\n"
"  if(ctrl){ctrl.abort();return;}\n"
"  const txt=inp.value.trim();if(!txt)return;\n"
"  inp.value='';history.push({role:'user',content:txt});addMsg('user',txt);\n"
"  const aEl=addMsg('assistant','');let acc='',lastDec=0,lastTok=0,dirty=false,rafTimer=null;\n"
"  function flushUI(){\n"
"    if(rafTimer){clearTimeout(rafTimer);rafTimer=null;}\n"
"    if(!dirty)return;dirty=false;\n"
"    renderAssistant(aEl,acc);\n"
"    if(lastTok>0){mWrite.textContent=lastDec.toFixed(2)+' tok/s';mTok.textContent=promptTok+' / '+lastTok;}\n"
"  }\n"
"  function schedUI(){dirty=true;if(!rafTimer){rafTimer=setTimeout(()=>requestAnimationFrame(flushUI),70);}}\n"
"  ctrl=new AbortController();sendBtn.textContent='Stop';mStat.textContent='PREFILL';\n"
"  try{\n"
"    const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},signal:ctrl.signal,body:JSON.stringify({\n"
"      messages:history,temperature:parseFloat(document.getElementById('temp').value)||0,\n"
"      top_p:parseFloat(document.getElementById('topp').value)||0.95,\n"
"      max_tokens:parseInt(document.getElementById('maxtok').value,10)||512,\n"
"      think:thinkBox.checked\n"
"    })});\n"
"    const reader=res.body.getReader(),dec=new TextDecoder();let buf='',ev='';\n"
"    while(true){\n"
"      const {value,done}=await reader.read();if(done)break;\n"
"      buf+=dec.decode(value,{stream:true});\n"
"      let nl;while((nl=buf.indexOf('\\n'))>=0){\n"
"        const line=buf.slice(0,nl).replace(/\\r$/,'');buf=buf.slice(nl+1);\n"
"        if(line.startsWith('event:')){ev=line.slice(6).trim();}\n"
"        else if(line.startsWith('data:')){\n"
"          const d=JSON.parse(line.slice(5).trim());\n"
"          if(ev==='stats'){promptTok=d.tokens;mRead.textContent=d.tok_s.toFixed(2)+' tok/s';mTok.textContent=promptTok+' / 0';mStat.textContent='DECODE';}\n"
"          else if(ev==='token'){acc+=d.text;lastDec=d.decode_tok_s;lastTok=d.tokens;schedUI();}\n"
"          else if(ev==='done'){flushUI();mRead.textContent=d.prefill_tok_s.toFixed(2)+' tok/s';mWrite.textContent=d.decode_tok_s.toFixed(2)+' tok/s';mTok.textContent=d.prompt_tokens+' / '+d.gen_tokens;if(isMoe)loadHealth();}\n"
"        }\n"
"      }\n"
"    }\n"
"    flushUI();\n"
"    if(acc){const e=acc.indexOf('</think>');history.push({role:'assistant',content:e>=0?acc.slice(e+8).trim():acc});}\n"
"    mStat.textContent='READY';\n"
"  }catch(err){flushUI();mStat.textContent=(err.name==='AbortError')?'STOPPED':'ERROR';}\n"
"  finally{ctrl=null;sendBtn.textContent='Send';}\n"
"}\n"
"sendBtn.onclick=run;\n"
"clearBtn.onclick=()=>{if(ctrl)ctrl.abort();history=[];chat.innerHTML='';mTok.textContent='0 / 0';mStat.textContent='READY';fetch('/api/reset',{method:'POST'}).catch(()=>{});};\n"
"thinkBox.onchange=()=>{fetch('/api/reset',{method:'POST'}).catch(()=>{});};\n"
"inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();run();}});\n"
"</script>\n"
"</body>\n"
"</html>\n";

/* ==================== Minimal Socket, UTF-8 & JSON Utilities ==================== */

static volatile sig_atomic_t g_stop_server = 0;

static void handle_stop_signal(int sig) {
    (void)sig;
    g_stop_server = 1;
}

static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

/* Returns length of leading prefix in buf[0..len) ending on a complete UTF-8 codepoint.
 * Holds back 1..3 trailing bytes of a valid incomplete lead+continuation sequence. */
static size_t utf8_complete_len(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b = buf[i];
        size_t seq = 1;
        if      ((b & 0x80u) == 0x00u) seq = 1;
        else if ((b & 0xE0u) == 0xC0u) seq = 2;
        else if ((b & 0xF0u) == 0xE0u) seq = 3;
        else if ((b & 0xF8u) == 0xF0u) seq = 4;
        else { i++; continue; }

        if (i + seq > len) {
            bool valid_partial = true;
            for (size_t k = i + 1; k < len; k++) {
                if ((buf[k] & 0xC0u) != 0x80u) {
                    valid_partial = false;
                    break;
                }
            }
            if (valid_partial) return i;
            i++;
            continue;
        }
        i += seq;
    }
    return len;
}

static size_t json_escape(const char *src, size_t src_len, char *dst, size_t dst_cap) {
    size_t w = 0;
    for (size_t i = 0; i < src_len && w + 8 < dst_cap; i++) {
        unsigned char c = (unsigned char)src[i];
        switch (c) {
            case '\"': dst[w++] = '\\'; dst[w++] = '\"'; break;
            case '\\': dst[w++] = '\\'; dst[w++] = '\\'; break;
            case '\b': dst[w++] = '\\'; dst[w++] = 'b';  break;
            case '\f': dst[w++] = '\\'; dst[w++] = 'f';  break;
            case '\n': dst[w++] = '\\'; dst[w++] = 'n';  break;
            case '\r': dst[w++] = '\\'; dst[w++] = 'r';  break;
            case '\t': dst[w++] = '\\'; dst[w++] = 't';  break;
            default:
                if (c < 0x20u) {
                    w += (size_t)snprintf(dst + w, dst_cap - w, "\\u%04x", c);
                } else {
                    dst[w++] = (char)c;
                }
                break;
        }
    }
    dst[w] = '\0';
    return w;
}

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

/* Parse a JSON string starting at opening '"'; returns newly allocated UTF-8 string. */
static char *parse_json_string(const char **pp) {
    const char *p = skip_ws(*pp);
    if (*p != '\"') return NULL;
    p++;
    size_t cap = 64, len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;

    while (*p && *p != '\"') {
        if (len + 8 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(out, cap);
            if (!nb) { free(out); return NULL; }
            out = nb;
        }
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '\"': out[len++] = '\"'; p++; break;
                case '\\': out[len++] = '\\'; p++; break;
                case '/':  out[len++] = '/';  p++; break;
                case 'b':  out[len++] = '\b'; p++; break;
                case 'f':  out[len++] = '\f'; p++; break;
                case 'n':  out[len++] = '\n'; p++; break;
                case 'r':  out[len++] = '\r'; p++; break;
                case 't':  out[len++] = '\t'; p++; break;
                case 'u': {
                    unsigned int cp = 0;
                    if (sscanf(p + 1, "%4x", &cp) == 1) {
                        if (cp < 0x80) {
                            out[len++] = (char)cp;
                        } else if (cp < 0x800) {
                            out[len++] = (char)(0xC0 | (cp >> 6));
                            out[len++] = (char)(0x80 | (cp & 0x3F));
                        } else {
                            out[len++] = (char)(0xE0 | (cp >> 12));
                            out[len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                            out[len++] = (char)(0x80 | (cp & 0x3F));
                        }
                        p += 5;
                    } else {
                        p++;
                    }
                    break;
                }
                default: out[len++] = *p++; break;
            }
        } else {
            out[len++] = *p++;
        }
    }
    if (*p == '\"') p++;
    out[len] = '\0';
    *pp = p;
    return out;
}

static const char *find_json_key(const char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += strlen(pat);
    p = skip_ws(p);
    if (*p != ':') return NULL;
    return skip_ws(p + 1);
}

typedef struct {
    char *role;
    char *content;
} OwnedMsg;

static size_t parse_chat_request(const char *body, OwnedMsg **out_msgs, GenParams *gp) {
    gp->temperature      = 0.6f;
    gp->top_p            = 0.95f;
    gp->top_k            = 20u;
    gp->min_p            = 0.0f;
    gp->presence_penalty = 0.0f;
    gp->repeat_penalty   = 1.0f;
    gp->max_tokens       = 512u;
    gp->enable_thinking  = true;

    const char *v;
    if ((v = find_json_key(body, "temperature")) != NULL)      gp->temperature = strtof(v, NULL);
    if ((v = find_json_key(body, "top_p")) != NULL)            gp->top_p = strtof(v, NULL);
    if ((v = find_json_key(body, "top_k")) != NULL)            gp->top_k = (uint32_t)strtoul(v, NULL, 10);
    if ((v = find_json_key(body, "min_p")) != NULL)            gp->min_p = strtof(v, NULL);
    if ((v = find_json_key(body, "presence_penalty")) != NULL) gp->presence_penalty = strtof(v, NULL);
    if ((v = find_json_key(body, "max_tokens")) != NULL)       gp->max_tokens = (uint32_t)strtoul(v, NULL, 10);
    if ((v = find_json_key(body, "think")) != NULL)            gp->enable_thinking = (strncmp(v, "true", 4) == 0);
    if (gp->max_tokens == 0) gp->max_tokens = 256;
    if (gp->max_tokens > 4096) gp->max_tokens = 4096;

    OwnedMsg *msgs = NULL;
    size_t n_msgs = 0, cap = 0;

    const char *arr = find_json_key(body, "messages");
    if (arr && *arr == '[') {
        const char *p = arr + 1;
        while (*p) {
            p = skip_ws(p);
            if (*p == ']' || *p == '\0') break;
            if (*p == ',') { p++; continue; }
            if (*p != '{') break;
            p++;

            char *role = NULL;
            char *content = NULL;
            while (*p && *p != '}') {
                p = skip_ws(p);
                if (*p == ',') { p++; continue; }
                if (*p == '}') break;
                char *k = parse_json_string(&p);
                if (!k) break;
                p = skip_ws(p);
                if (*p == ':') p++;
                p = skip_ws(p);
                if (*p == '\"') {
                    char *val = parse_json_string(&p);
                    if (strcmp(k, "role") == 0) { free(role); role = val; }
                    else if (strcmp(k, "content") == 0) { free(content); content = val; }
                    else free(val);
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
                free(k);
            }
            if (*p == '}') p++;
            if (role && content) {
                if (n_msgs == cap) {
                    cap = cap ? cap * 2 : 8;
                    msgs = (OwnedMsg *)realloc(msgs, cap * sizeof(OwnedMsg));
                }
                msgs[n_msgs].role = role;
                msgs[n_msgs].content = content;
                n_msgs++;
            } else {
                free(role);
                free(content);
            }
        }
    } else if ((v = find_json_key(body, "prompt")) != NULL && *v == '\"') {
        const char *p = v;
        char *content = parse_json_string(&p);
        if (content) {
            msgs = (OwnedMsg *)malloc(sizeof(OwnedMsg));
            msgs[0].role = strdup("user");
            msgs[0].content = content;
            n_msgs = 1;
        }
    }

    *out_msgs = msgs;
    return n_msgs;
}

/* ==================== SSE Streaming Callbacks (with UTF-8 buffering) ==================== */

typedef struct {
    int      fd;
    bool     broken;
    uint8_t  utf8_pend[8];
    size_t   utf8_len;
    uint32_t last_token_id;
    double   last_decode_tok_s;
    uint32_t last_gen_tokens;
} SseClient;

static bool sse_emit_text(SseClient *c, const char *text, size_t text_len,
                          uint32_t token_id, double decode_tok_s, uint32_t gen_tokens) {
    if (c->broken) return false;
    char esc[1536];
    json_escape(text, text_len, esc, sizeof(esc));
    char buf[2048];
    int n = snprintf(buf, sizeof(buf),
                     "event: token\ndata: {\"text\":\"%s\",\"id\":%u,\"decode_tok_s\":%.2f,\"tokens\":%u}\n\n",
                     esc, token_id, decode_tok_s, gen_tokens);
    if (n <= 0 || send_all(c->fd, buf, (size_t)n) != 0) {
        c->broken = true;
        return false;
    }
    return true;
}

static void sse_on_prefill(uint32_t prompt_tokens, double prefill_ms,
                           double prefill_tok_s, void *ud) {
    SseClient *c = (SseClient *)ud;
    if (c->broken) return;
    char buf[256];
    int n = snprintf(buf, sizeof(buf),
                     "event: stats\ndata: {\"phase\":\"prefill\",\"tokens\":%u,\"ms\":%.2f,\"tok_s\":%.2f}\n\n",
                     prompt_tokens, prefill_ms, prefill_tok_s);
    if (n > 0 && send_all(c->fd, buf, (size_t)n) != 0) c->broken = true;
}

static bool sse_on_token(const char *piece, size_t piece_len, uint32_t token_id,
                         double decode_tok_s, uint32_t gen_tokens, void *ud) {
    SseClient *c = (SseClient *)ud;
    if (c->broken) return false;

    c->last_token_id     = token_id;
    c->last_decode_tok_s = decode_tok_s;
    c->last_gen_tokens   = gen_tokens;

    /* Combine held trailing incomplete UTF-8 bytes (0..3 bytes) with new piece */
    uint8_t stack_buf[512];
    size_t total = c->utf8_len + piece_len;
    uint8_t *comb = (total <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total);
    if (!comb) return false;

    if (c->utf8_len > 0) memcpy(comb, c->utf8_pend, c->utf8_len);
    if (piece_len > 0)   memcpy(comb + c->utf8_len, piece, piece_len);

    size_t emit_len = utf8_complete_len(comb, total);
    size_t rem      = total - emit_len;
    if (rem > sizeof(c->utf8_pend)) {
        emit_len = total;
        rem = 0;
    }
    if (rem > 0) memcpy(c->utf8_pend, comb + emit_len, rem);
    c->utf8_len = rem;

    bool ok = true;
    if (emit_len > 0) {
        ok = sse_emit_text(c, (const char *)comb, emit_len, token_id, decode_tok_s, gen_tokens);
    }

    if (comb != stack_buf) free(comb);
    return ok;
}

static void sse_flush_utf8(SseClient *c) {
    if (!c->broken && c->utf8_len > 0) {
        sse_emit_text(c, (const char *)c->utf8_pend, c->utf8_len,
                      c->last_token_id, c->last_decode_tok_s, c->last_gen_tokens);
        c->utf8_len = 0;
    }
}

/* ==================== HTTP Request Handling ==================== */

static pthread_mutex_t g_infer_lock = PTHREAD_MUTEX_INITIALIZER;

static void handle_client(const ServerEngine *engine, int cfd) {
    size_t cap = 16384, len = 0;
    char *req = (char *)malloc(cap);
    if (!req) return;

    const char *hdr_end = NULL;
    size_t content_length = 0;
    size_t hdr_bytes = 0;

    while (len < 1024u * 1024u) {
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(req, cap);
            if (!nb) { free(req); return; }
            req = nb;
        }
        ssize_t n = recv(cfd, req + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
        req[len] = '\0';

        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                hdr_bytes = (size_t)(hdr_end - req) + 4u;
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                if (cl && cl < hdr_end) {
                    content_length = (size_t)strtoull(cl + 15, NULL, 10);
                }
            }
        }
        if (hdr_end && len >= hdr_bytes + content_length) break;
    }

    if (!hdr_end) {
        free(req);
        return;
    }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);

    if (strcmp(method, "OPTIONS") == 0) {
        const char *resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, resp, strlen(resp));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        char hdr[256];
        size_t blen = strlen(INDEX_HTML);
        int hn = snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 200 OK\r\n"
                          "Content-Type: text/html; charset=utf-8\r\n"
                          "Cache-Control: no-store\r\n"
                          "Content-Length: %zu\r\n"
                          "Connection: close\r\n\r\n",
                          blen);
        send_all(cfd, hdr, (size_t)hn);
        send_all(cfd, INDEX_HTML, blen);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char body[640];
        int bn;
        if (engine->info.is_moe && engine->get_moe_stats) {
            double hit_rate = 0.0, cache_mb = 0.0;
            engine->get_moe_stats(engine->impl, &hit_rate, &cache_mb);
            bn = snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"model\":\"%s\",\"device\":\"%s\","
                          "\"sdot\":%s,\"layers\":%u,\"dim\":%u,\"max_seq_len\":%u,\"gpu_mb\":%.2f,"
                          "\"expert_hit_rate\":%.4f,\"cache_mb\":%.2f}",
                          engine->info.model_name ? engine->info.model_name : "qwen4",
                          engine->info.device_name ? engine->info.device_name : "Vulkan",
                          engine->info.has_sdot ? "true" : "false",
                          engine->info.n_layers, engine->info.dim, engine->info.max_seq_len,
                          (double)engine->info.gpu_mem_bytes / (1024.0 * 1024.0),
                          hit_rate, cache_mb);
        } else {
            bn = snprintf(body, sizeof(body),
                          "{\"status\":\"ok\",\"model\":\"%s\",\"device\":\"%s\","
                          "\"sdot\":%s,\"layers\":%u,\"dim\":%u,\"max_seq_len\":%u,\"gpu_mb\":%.2f}",
                          engine->info.model_name ? engine->info.model_name : "qwen3",
                          engine->info.device_name ? engine->info.device_name : "Vulkan",
                          engine->info.has_sdot ? "true" : "false",
                          engine->info.n_layers, engine->info.dim, engine->info.max_seq_len,
                          (double)engine->info.gpu_mem_bytes / (1024.0 * 1024.0));
        }
        char hdr[256];
        int hn = snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 200 OK\r\n"
                          "Content-Type: application/json\r\n"
                          "Cache-Control: no-store\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Content-Length: %d\r\n"
                          "Connection: close\r\n\r\n",
                          bn);
        send_all(cfd, hdr, (size_t)hn);
        send_all(cfd, body, (size_t)bn);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/reset") == 0) {
        if (engine->reset_cache) {
            pthread_mutex_lock(&g_infer_lock);
            engine->reset_cache(engine->impl);
            pthread_mutex_unlock(&g_infer_lock);
        }
        const char *ok =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/json\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Content-Length: 15\r\n"
            "Connection: close\r\n\r\n"
            "{\"reset\":true}\n";
        send_all(cfd, ok, strlen(ok));
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
        const char *body = req + hdr_bytes;
        OwnedMsg *omsgs = NULL;
        GenParams gp;
        size_t n_msgs = parse_chat_request(body, &omsgs, &gp);

        if (n_msgs == 0) {
            const char *bad =
                "HTTP/1.1 400 Bad Request\r\n"
                "Content-Type: application/json\r\n"
                "Connection: close\r\n\r\n"
                "{\"error\":\"missing messages or prompt\"}";
            send_all(cfd, bad, strlen(bad));
        } else {
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n"
                "Access-Control-Allow-Origin: *\r\n\r\n";
            if (send_all(cfd, sse_hdr, strlen(sse_hdr)) == 0) {
                ChatMessage *cmsgs = (ChatMessage *)malloc(n_msgs * sizeof(ChatMessage));
                for (size_t i = 0; i < n_msgs; i++) {
                    cmsgs[i].role = omsgs[i].role;
                    cmsgs[i].content = omsgs[i].content;
                }

                SseClient client = { .fd = cfd, .broken = false };
                GenStats stats = {0};

                pthread_mutex_lock(&g_infer_lock);
                engine->generate_chat(engine->impl, cmsgs, n_msgs, &gp,
                                      sse_on_prefill, sse_on_token, &client, &stats);
                pthread_mutex_unlock(&g_infer_lock);

                sse_flush_utf8(&client);

                if (!client.broken) {
                    char done_ev[256];
                    int dn = snprintf(done_ev, sizeof(done_ev),
                                      "event: done\ndata: {\"prompt_tokens\":%u,\"gen_tokens\":%u,"
                                      "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f}\n\n",
                                      stats.prompt_tokens, stats.gen_tokens,
                                      stats.prefill_tok_s, stats.decode_tok_s);
                    send_all(cfd, done_ev, (size_t)dn);
                }
                free(cmsgs);
            }
            for (size_t i = 0; i < n_msgs; i++) {
                free(omsgs[i].role);
                free(omsgs[i].content);
            }
            free(omsgs);
        }
    } else {
        const char *nf =
            "HTTP/1.1 404 Not Found\r\n"
            "Content-Type: text/plain\r\n"
            "Connection: close\r\n\r\nNot Found\n";
        send_all(cfd, nf, strlen(nf));
    }

    free(req);
}

int server_run(const ServerEngine *engine, const char *host, uint16_t port) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    g_stop_server = 0;

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("[server] socket");
        return -1;
    }

    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[server] invalid bind host '%s'\n", host);
        close(sfd);
        return -1;
    }

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("[server] bind");
        close(sfd);
        return -1;
    }
    if (listen(sfd, 16) != 0) {
        perror("[server] listen");
        close(sfd);
        return -1;
    }

    fprintf(stderr, "[server] listening on http://%s:%u  (Ctrl+C to stop)\n", host, port);

    while (!g_stop_server) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(sfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("[server] accept");
            break;
        }
        handle_client(engine, cfd);
        close(cfd);
    }

    fprintf(stderr, "\n[server] shutting down cleanly...\n");
    close(sfd);
    return 0;
}
