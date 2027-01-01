/* ============================================================================
 * mali-llm — Claude Mobile App Faithful Web Application
 * Zero external dependencies · Real SSE streaming · Dynamic local Model Picker
 * Real TTS, Web Speech Dictation & Voice Mode, Web Share, Feedback, File Attach,
 * Projects, Code & Artifacts workspaces · Android Xiaomi 15T optimized
 * ============================================================================ */

(function (global) {
  'use strict';

  /* ==================== Pure Utilities & Markdown Engine ==================== */

  function escHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return '—';
    const gb = bytes / (1024 * 1024 * 1024);
    if (gb >= 1) return gb.toFixed(2) + ' Go';
    return (bytes / (1024 * 1024)).toFixed(0) + ' Mo';
  }

  function formatGpuMb(mb) {
    if (!mb || mb <= 0) return '0.00 Go GPU';
    if (mb >= 1024) return (mb / 1024).toFixed(2) + ' Go GPU';
    return Math.round(mb) + ' Mo GPU';
  }

  function sanitizeUrl(url) {
    const u = String(url || '').trim();
    if (/^(https?:\/\/|mailto:|\/|#)/i.test(u)) return u;
    return '';
  }

  function splitThinking(rawText, opts) {
    const clean = String(rawText || '')
      .replace(/<\|im_end\|>/g, '')
      .replace(/<\|endoftext\|>/g, '');
    const implicitThink = !!(opts && opts.implicitThink);

    const endIdx = clean.indexOf('</think>');
    const startIdx = clean.indexOf('<think>');

    if (implicitThink) {
      if (endIdx !== -1) {
        const before = clean.slice(0, endIdx).replace(/^\s*<think>\s*/, '').trim();
        const after = clean.slice(endIdx + 8).replace(/^\s+/, '');
        return { think: before, answer: after, isThinking: false };
      }
      return { think: clean.replace(/^\s*<think>\s*/, ''), answer: '', isThinking: true };
    }

    if (startIdx !== -1 && startIdx <= 8) {
      const afterStart = clean.slice(startIdx + 7);
      const closeInAfter = afterStart.indexOf('</think>');
      if (closeInAfter !== -1) {
        return {
          think: afterStart.slice(0, closeInAfter).trim(),
          answer: afterStart.slice(closeInAfter + 8).replace(/^\s+/, ''),
          isThinking: false
        };
      }
      return { think: afterStart.replace(/^\s+/, ''), answer: '', isThinking: true };
    }

    if (endIdx !== -1) {
      return {
        think: clean.slice(0, endIdx).trim(),
        answer: clean.slice(endIdx + 8).replace(/^\s+/, ''),
        isThinking: false
      };
    }

    return { think: '', answer: clean, isThinking: false };
  }

  function formatMathExpr(expr) {
    let s = escHtml(expr.trim());
    const map = [
      [/\\alpha(?![A-Za-z])/g, 'α'], [/\\beta(?![A-Za-z])/g, 'β'], [/\\gamma(?![A-Za-z])/g, 'γ'], [/\\delta(?![A-Za-z])/g, 'δ'],
      [/\\epsilon(?![A-Za-z])/g, 'ε'], [/\\varepsilon(?![A-Za-z])/g, 'ε'], [/\\theta(?![A-Za-z])/g, 'θ'], [/\\lambda(?![A-Za-z])/g, 'λ'],
      [/\\mu(?![A-Za-z])/g, 'μ'], [/\\pi(?![A-Za-z])/g, 'π'], [/\\rho(?![A-Za-z])/g, 'ρ'], [/\\sigma(?![A-Za-z])/g, 'σ'],
      [/\\tau(?![A-Za-z])/g, 'τ'], [/\\phi(?![A-Za-z])/g, 'φ'], [/\\omega(?![A-Za-z])/g, 'ω'], [/\\Delta(?![A-Za-z])/g, 'Δ'],
      [/\\Sigma(?![A-Za-z])/g, 'Σ'], [/\\Omega(?![A-Za-z])/g, 'Ω'], [/\\Pi(?![A-Za-z])/g, 'Π'], [/\\Gamma(?![A-Za-z])/g, 'Γ'],
      [/\\sum(?![A-Za-z])/g, '∑'], [/\\prod(?![A-Za-z])/g, '∏'], [/\\int(?![A-Za-z])/g, '∫'], [/\\partial(?![A-Za-z])/g, '∂'],
      [/\\nabla(?![A-Za-z])/g, '∇'], [/\\infty(?![A-Za-z])/g, '∞'], [/\\pm(?![A-Za-z])/g, '±'], [/\\times(?![A-Za-z])/g, '×'],
      [/\\cdot(?![A-Za-z])/g, '·'], [/\\div(?![A-Za-z])/g, '÷'], [/\\leq?(?![A-Za-z])/g, '≤'], [/\\geq?(?![A-Za-z])/g, '≥'],
      [/\\neq?(?![A-Za-z])/g, '≠'], [/\\approx(?![A-Za-z])/g, '≈'], [/\\equiv(?![A-Za-z])/g, '≡'], [/\\in(?![A-Za-z])/g, '∈'],
      [/\\notin(?![A-Za-z])/g, '∉'], [/\\subset(?![A-Za-z])/g, '⊂'], [/\\forall(?![A-Za-z])/g, '∀'], [/\\exists(?![A-Za-z])/g, '∃'],
      [/\\rightarrow(?![A-Za-z])|\\to(?![A-Za-z])/g, '→'], [/\\leftarrow(?![A-Za-z])/g, '←'], [/\\Rightarrow(?![A-Za-z])/g, '⇒'],
      [/\\iff(?![A-Za-z])/g, '⇔'], [/\\sqrt\{([^}]+)\}/g, '√($1)'],
      [/\\frac\{([^}]+)\}\{([^}]+)\}/g, '($1)/($2)'],
      [/\\text\{([^}]+)\}/g, '$1'], [/\\mathrm\{([^}]+)\}/g, '$1'],
      [/\\mathbf\{([^}]+)\}/g, '<strong>$1</strong>'],
      [/\^\{([^}]+)\}/g, '<sup>$1</sup>'], [/\^([a-zA-Z0-9])/g, '<sup>$1</sup>'],
      [/_\{([^}]+)\}/g, '<sub>$1</sub>'], [/_([a-zA-Z0-9])/g, '<sub>$1</sub>'],
      [/\\left(?![A-Za-z])|\\right(?![A-Za-z])/g, ''], [/\\[,;:! ]/g, ' ']
    ];
    for (let i = 0; i < map.length; i++) s = s.replace(map[i][0], map[i][1]);
    return s;
  }

  const LANG_KEYWORDS = {
    c: /\b(?:auto|break|case|char|const|continue|default|do|double|else|enum|extern|float|for|goto|if|inline|int|long|register|restrict|return|short|signed|sizeof|static|struct|switch|typedef|union|unsigned|void|volatile|while|bool|true|false|NULL|_Static_assert|size_t|uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|int32_t|int64_t|uintptr_t)\b/,
    glsl: /\b(?:layout|binding|set|buffer|readonly|writeonly|uniform|push_constant|shared|in|out|inout|const|void|bool|int|uint|float|double|vec2|vec3|vec4|ivec2|ivec3|ivec4|uvec2|uvec3|uvec4|mat2|mat3|mat4|float16_t|uint8_t|int8_t|if|else|for|while|do|return|break|continue|struct|barrier|memoryBarrierShared|subgroupAdd|dotPacked4x8EXT|true|false)\b/,
    python: /\b(?:False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield|self|int|float|str|list|dict|tuple|set|bool)\b/,
    js: /\b(?:async|await|break|case|catch|class|const|continue|debugger|default|delete|do|else|export|extends|false|finally|for|from|function|if|import|in|instanceof|let|new|null|of|return|static|super|switch|this|throw|true|try|typeof|undefined|var|void|while|yield|interface|type|enum|implements|private|public|readonly)\b/,
    bash: /\b(?:if|then|else|elif|fi|for|do|done|while|until|case|esac|in|function|return|local|export|unset|readonly|shift|exit|echo|printf|cd|ls|grep|sed|awk|curl|make|git|clang|python3|sudo|true|false)\b/,
    rust: /\b(?:as|async|await|break|const|continue|crate|dyn|else|enum|extern|false|fn|for|if|impl|in|let|loop|match|mod|move|mut|pub|ref|return|self|Self|static|struct|super|trait|true|type|unsafe|use|where|while|u8|u16|u32|u64|usize|i32|i64|f32|f64|bool|String|Vec|Option|Result)\b/,
    sql: /\b(?:SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|INDEX|JOIN|LEFT|RIGHT|INNER|OUTER|ON|GROUP|BY|ORDER|HAVING|LIMIT|OFFSET|AS|AND|OR|NOT|NULL|PRIMARY|KEY|FOREIGN|DISTINCT|COUNT|SUM|AVG|MAX|MIN|UNION|ALL|CASE|WHEN|THEN|ELSE|END)\b/i
  };

  function normalizeLang(raw) {
    const l = String(raw || '').toLowerCase().trim();
    if (l === 'c++' || l === 'cpp' || l === 'cxx' || l === 'h' || l === 'hpp') return 'c';
    if (l === 'comp' || l === 'vert' || l === 'frag' || l === 'vulkan') return 'glsl';
    if (l === 'py') return 'python';
    if (l === 'javascript' || l === 'ts' || l === 'typescript' || l === 'jsx' || l === 'tsx') return 'js';
    if (l === 'sh' || l === 'shell' || l === 'zsh') return 'bash';
    if (l === 'rs') return 'rust';
    return l;
  }

  function langToExt(lang) {
    const l = normalizeLang(lang);
    const map = { c: 'c', glsl: 'comp', python: 'py', js: 'js', bash: 'sh', rust: 'rs', sql: 'sql', json: 'json', html: 'html', css: 'css', diff: 'diff' };
    return map[l] || 'txt';
  }

  function highlightCode(code, rawLang) {
    const lang = normalizeLang(rawLang);
    if (lang === 'diff' || lang === 'patch') {
      return String(code).split('\n').map(function (ln) {
        const safe = ln.length ? escHtml(ln) : ' ';
        if (ln.startsWith('+++') || ln.startsWith('---')) return '<span class="diff-line tok-com">' + safe + '</span>';
        if (ln.startsWith('@@')) return '<span class="diff-line diff-hunk">' + safe + '</span>';
        if (ln.startsWith('+')) return '<span class="diff-line diff-add">' + safe + '</span>';
        if (ln.startsWith('-')) return '<span class="diff-line diff-del">' + safe + '</span>';
        return '<span class="diff-line">' + safe + '</span>';
      }).join('');
    }
    if (lang === 'json') {
      return escHtml(code).replace(
        /(&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;)(\s*:)?|\b(true|false|null)\b|\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g,
        function (m, str, colon, lit, num) {
          if (str) return '<span class="' + (colon ? 'tok-fn' : 'tok-str') + '">' + str + '</span>' + (colon || '');
          if (lit) return '<span class="tok-kw">' + lit + '</span>';
          if (num) return '<span class="tok-num">' + num + '</span>';
          return m;
        }
      );
    }
    if (lang === 'html' || lang === 'xml' || lang === 'svg') {
      return escHtml(code).replace(
        /(&lt;!--[\s\S]*?--&gt;)|(&lt;\/?[a-zA-Z0-9:-]+)|(\s[a-zA-Z0-9:-]+)(=)(&quot;[^&]*?&quot;|&#39;[^&]*?&#39;)/g,
        function (m, com, tag, attr, eq, val) {
          if (com) return '<span class="tok-com">' + com + '</span>';
          if (tag) return '<span class="tok-kw">' + tag + '</span>';
          if (attr) return '<span class="tok-fn">' + attr + '</span>' + eq + '<span class="tok-str">' + val + '</span>';
          return m;
        }
      );
    }
    if (lang === 'css') {
      return escHtml(code).replace(
        /(\/\*[\s\S]*?\*\/)|(--[a-zA-Z0-9-]+)|([a-z-]+)(?=\s*:)|(#[0-9a-fA-F]{3,8}\b|\b\d+(?:\.\d+)?(?:px|rem|em|%|vh|dvh|ms|s|deg)?\b)/g,
        function (m, com, cssVar, prop, num) {
          if (com) return '<span class="tok-com">' + com + '</span>';
          if (cssVar) return '<span class="tok-type">' + cssVar + '</span>';
          if (prop) return '<span class="tok-fn">' + prop + '</span>';
          if (num) return '<span class="tok-num">' + num + '</span>';
          return m;
        }
      );
    }

    const kwRe = LANG_KEYWORDS[lang];
    if (!kwRe) return escHtml(code);

    const hashComments = (lang === 'python' || lang === 'bash');
    const preproc = (lang === 'c' || lang === 'glsl');
    const src = String(code);
    let out = '';
    let i = 0;
    const n = src.length;

    while (i < n) {
      const ch = src[i];
      const next = src[i + 1];
      if (!hashComments && ch === '/' && next === '*') {
        const end = src.indexOf('*/', i + 2);
        const stop = end === -1 ? n : end + 2;
        out += '<span class="tok-com">' + escHtml(src.slice(i, stop)) + '</span>';
        i = stop;
        continue;
      }
      if ((!hashComments && ch === '/' && next === '/') || (hashComments && ch === '#')) {
        let stop = src.indexOf('\n', i);
        if (stop === -1) stop = n;
        out += '<span class="tok-com">' + escHtml(src.slice(i, stop)) + '</span>';
        i = stop;
        continue;
      }
      if (preproc && ch === '#' && (i === 0 || src[i - 1] === '\n')) {
        let stop = src.indexOf('\n', i);
        if (stop === -1) stop = n;
        out += '<span class="tok-type">' + escHtml(src.slice(i, stop)) + '</span>';
        i = stop;
        continue;
      }
      if (ch === '"' || ch === "'" || (lang === 'js' && ch === '`')) {
        let j = i + 1;
        while (j < n) {
          if (src[j] === '\\') { j += 2; continue; }
          if (src[j] === ch) { j++; break; }
          if (src[j] === '\n' && ch !== '`') break;
          j++;
        }
        out += '<span class="tok-str">' + escHtml(src.slice(i, j)) + '</span>';
        i = j;
        continue;
      }
      if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))) {
        let j = i;
        if (ch === '0' && (next === 'x' || next === 'X')) {
          j += 2;
          while (j < n && /[0-9a-fA-F_uUlL]/.test(src[j])) j++;
        } else {
          while (j < n && /[0-9._eE+-fFuUlL]/.test(src[j])) {
            if ((src[j] === '+' || src[j] === '-') && src[j - 1] !== 'e' && src[j - 1] !== 'E') break;
            j++;
          }
        }
        out += '<span class="tok-num">' + escHtml(src.slice(i, j)) + '</span>';
        i = j;
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(src[j])) j++;
        const word = src.slice(i, j);
        if (kwRe.test(word)) out += '<span class="tok-kw">' + escHtml(word) + '</span>';
        else if (src[j] === '(') out += '<span class="tok-fn">' + escHtml(word) + '</span>';
        else if (/^[A-Z][A-Za-z0-9_]*$/.test(word) && word.length > 1) out += '<span class="tok-type">' + escHtml(word) + '</span>';
        else out += escHtml(word);
        i = j;
        continue;
      }
      out += escHtml(ch);
      i++;
    }
    return out;
  }

  function renderInline(text) {
    const placeholders = [];
    function stash(html) {
      const idx = placeholders.length;
      placeholders.push(html);
      return '\x00PH' + idx + '\x00';
    }
    let s = String(text);
    s = s.replace(/`([^`\n]+?)`/g, function (_, code) {
      return stash('<code class="inline-code">' + escHtml(code) + '</code>');
    });
    s = s.replace(/\\\((.+?)\\\)/g, function (_, expr) {
      return stash('<span class="math-inline">' + formatMathExpr(expr) + '</span>');
    });
    s = s.replace(/(^|[^\\$])\$([^\s$][^$\n]*?[^\s$]|[^\s$])\$(?!\d)/g, function (_, pre, expr) {
      return pre + stash('<span class="math-inline">' + formatMathExpr(expr) + '</span>');
    });
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (_, label, url) {
      const safe = sanitizeUrl(url);
      if (!safe) return escHtml(label);
      return stash('<a href="' + escHtml(safe) + '" target="_blank" rel="noopener noreferrer">' + escHtml(label) + '</a>');
    });
    s = escHtml(s);
    s = s.replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>');
    s = s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^A-Za-z0-9_])__([^_\n].*?[^_\n]|[^_\n])__(?![A-Za-z0-9_])/g, '$1<strong>$2</strong>');
    s = s.replace(/(^|[^\w*])\*([^\s*][^*]*?[^\s*]|[^\s*])\*(?!\*)/g, '$1<em>$2</em>');
    s = s.replace(/~~(.+?)~~/g, '<del>$1</del>');
    s = s.replace(/\x00PH(\d+)\x00/g, function (_, idx) { return placeholders[Number(idx)] || ''; });
    return s;
  }

  function renderMarkdown(md, codeRegistry) {
    const src = String(md || '').replace(/\r\n?/g, '\n');
    if (!src.trim()) return '';
    const lines = src.split('\n');
    const html = [];
    let i = 0;

    function isTableSep(line) {
      return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
    }
    function splitTableRow(line) {
      let t = line.trim();
      if (t.startsWith('|')) t = t.slice(1);
      if (t.endsWith('|')) t = t.slice(0, -1);
      return t.split('|').map(function (c) { return c.trim(); });
    }

    while (i < lines.length) {
      const line = lines[i];
      if (/^\s*$/.test(line)) { i++; continue; }

      const fenceMatch = line.match(/^\s*(`{3,}|~{3,})\s*([^\s`~]*)\s*$/);
      if (fenceMatch) {
        const fenceChar = fenceMatch[1][0];
        const fenceLen = fenceMatch[1].length;
        const lang = fenceMatch[2] || '';
        const codeLines = [];
        i++;
        while (i < lines.length) {
          const closeRe = new RegExp('^\\s*' + fenceChar + '{' + fenceLen + ',}\\s*$');
          if (closeRe.test(lines[i])) { i++; break; }
          codeLines.push(lines[i]);
          i++;
        }
        const rawCode = codeLines.join('\n');
        const cid = 'cb_' + Math.random().toString(36).slice(2, 10);
        if (codeRegistry) codeRegistry.set(cid, rawCode);
        const langLabel = lang ? escHtml(lang) : 'texte';
        html.push(
          '<div class="code-block">' +
            '<div class="code-block-header">' +
              '<span class="code-lang">' + langLabel + '</span>' +
              '<button type="button" class="code-copy-btn" data-copy-code="' + cid + '">' +
                '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>' +
                '<span>Copier</span>' +
              '</button>' +
            '</div>' +
            '<pre class="code-pre"><code>' + highlightCode(rawCode, lang) + '</code></pre>' +
          '</div>'
        );
        continue;
      }

      if (/^\s*\$\$/.test(line) || /^\s*\\\[/.test(line)) {
        const isBracket = /^\s*\\\[/.test(line);
        const single = isBracket ? line.match(/^\s*\\\[(.+?)\\\]\s*$/) : line.match(/^\s*\$\$(.+?)\$\$\s*$/);
        if (single) { html.push('<div class="math-block">' + formatMathExpr(single[1]) + '</div>'); i++; continue; }
        const mLines = [];
        const firstRem = line.replace(/^\s*(\$\$|\\\[)/, '');
        if (firstRem.trim()) mLines.push(firstRem);
        i++;
        while (i < lines.length) {
          if (isBracket ? /\\\]\s*$/.test(lines[i]) : /\$\$\s*$/.test(lines[i])) {
            const tail = lines[i].replace(/(\$\$|\\\])\s*$/, '');
            if (tail.trim()) mLines.push(tail);
            i++;
            break;
          }
          mLines.push(lines[i]);
          i++;
        }
        html.push('<div class="math-block">' + formatMathExpr(mLines.join(' ')) + '</div>');
        continue;
      }

      const hMatch = line.match(/^\s*(#{1,4})\s+(.+?)\s*#*\s*$/);
      if (hMatch) {
        const lvl = hMatch[1].length;
        html.push('<h' + lvl + '>' + renderInline(hMatch[2]) + '</h' + lvl + '>');
        i++;
        continue;
      }

      if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) { html.push('<hr>'); i++; continue; }

      if (i + 1 < lines.length && line.includes('|') && isTableSep(lines[i + 1])) {
        const headers = splitTableRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && !/^\s*$/.test(lines[i])) {
          rows.push(splitTableRow(lines[i]));
          i++;
        }
        let tbl = '<div class="table-wrap"><table><thead><tr>';
        for (let c = 0; c < headers.length; c++) tbl += '<th>' + renderInline(headers[c]) + '</th>';
        tbl += '</tr></thead><tbody>';
        for (let r = 0; r < rows.length; r++) {
          tbl += '<tr>';
          for (let c = 0; c < headers.length; c++) tbl += '<td>' + renderInline(rows[r][c] || '') + '</td>';
          tbl += '</tr>';
        }
        tbl += '</tbody></table></div>';
        html.push(tbl);
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        const qLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ''));
          i++;
        }
        html.push('<blockquote>' + renderMarkdown(qLines.join('\n'), codeRegistry) + '</blockquote>');
        continue;
      }

      const listMatch = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.+)$/);
      if (listMatch) {
        const isOrdered = /\d/.test(listMatch[2]);
        const tag = isOrdered ? 'ol' : 'ul';
        const baseIndent = listMatch[1].length;
        const items = [];
        while (i < lines.length) {
          const lm = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.+)$/);
          if (!lm) break;
          const ind = lm[1].length;
          const ord = /\d/.test(lm[2]);
          if (ind === baseIndent && ord !== isOrdered) break;
          if (ind > baseIndent && items.length > 0) items[items.length - 1].sub.push(lines[i]);
          else items.push({ text: lm[3], sub: [] });
          i++;
        }
        let out = '<' + tag + '>';
        for (let k = 0; k < items.length; k++) {
          const taskMatch = !isOrdered ? items[k].text.match(/^\[([ xX])\]\s+(.+)$/) : null;
          if (taskMatch) {
            const checked = taskMatch[1].toLowerCase() === 'x';
            const chk = checked ? '<svg viewBox="0 0 24 24" width="10" height="10" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>' : '';
            out += '<li class="task-item"><span class="task-box' + (checked ? ' is-checked' : '') + '">' + chk + '</span><span>' + renderInline(taskMatch[2]);
          } else {
            out += '<li>' + renderInline(items[k].text);
          }
          if (items[k].sub.length > 0) {
            const minInd = Math.min.apply(null, items[k].sub.map(function (l) { return l.match(/^\s*/)[0].length; }));
            out += renderMarkdown(items[k].sub.map(function (l) { return l.slice(minInd); }).join('\n'), codeRegistry);
          }
          out += taskMatch ? '</span></li>' : '</li>';
        }
        out += '</' + tag + '>';
        html.push(out);
        continue;
      }

      const pLines = [];
      while (i < lines.length) {
        const cur = lines[i];
        if (/^\s*$/.test(cur) || /^\s*(`{3,}|~{3,})/.test(cur) || /^\s*(#{1,4})\s+/.test(cur) ||
            /^\s*>\s?/.test(cur) || /^\s*(?:---+|\*\*\*+|___+)\s*$/.test(cur) ||
            /^\s*([-*+]|\d+[.)])\s+/.test(cur) || /^\s*(\$\$|\\\[)/.test(cur) ||
            (i + 1 < lines.length && cur.includes('|') && isTableSep(lines[i + 1]))) break;
        pLines.push(cur);
        i++;
      }
      html.push('<p>' + pLines.map(renderInline).join('<br>') + '</p>');
    }
    return html.join('\n');
  }

  function extractCodeBlocks(conversations) {
    const out = [];
    const fenceRe = /```([^\s`]*)\n([\s\S]*?)```/g;
    (conversations || []).forEach(function (chat) {
      (chat.messages || []).forEach(function (msg) {
        if (msg.role !== 'assistant' || !msg.content) return;
        let m;
        fenceRe.lastIndex = 0;
        let idx = 0;
        while ((m = fenceRe.exec(msg.content)) !== null) {
          const code = m[2].replace(/\n$/, '');
          if (code.trim().length < 8) continue;
          out.push({
            id: msg.id + '_' + idx++,
            lang: (m[1] || 'texte').toLowerCase(),
            code: code,
            chatId: chat.id,
            chatTitle: chat.title || 'Discussion',
            modelName: msg.modelName || chat.modelId || 'mali-llm',
            createdAt: msg.createdAt || chat.updatedAt || 0
          });
        }
      });
    });
    return out.sort(function (a, b) { return b.createdAt - a.createdAt; });
  }

  function extractArtifacts(conversations) {
    const out = [];
    (conversations || []).forEach(function (chat) {
      (chat.messages || []).forEach(function (msg) {
        if (msg.role !== 'assistant' || !msg.content) return;
        const txt = msg.content;
        // 1. Code blocks >= 6 lines
        const fenceRe = /```([^\s`]*)\n([\s\S]*?)```/g;
        let m, idx = 0;
        while ((m = fenceRe.exec(txt)) !== null) {
          const code = m[2].replace(/\n$/, '');
          const nLines = code.split('\n').length;
          if (nLines >= 6) {
            const lang = (m[1] || 'code').toLowerCase();
            out.push({
              id: msg.id + '_code_' + idx++,
              kind: 'code',
              lang: lang,
              title: (chat.title || 'Extrait') + ' (' + lang + ')',
              preview: code.split('\n').slice(0, 3).join('\n'),
              content: code,
              chatId: chat.id,
              chatTitle: chat.title || 'Discussion',
              createdAt: msg.createdAt || chat.updatedAt || 0
            });
          }
        }
        // 2. Markdown tables
        if (/\|.+\|\n\|[\s:|-]+\|/.test(txt)) {
          out.push({
            id: msg.id + '_tbl',
            kind: 'table',
            lang: 'markdown',
            title: 'Tableau · ' + (chat.title || 'Discussion'),
            preview: 'Tableau comparatif / structuré issu de la réponse',
            content: txt,
            chatId: chat.id,
            chatTitle: chat.title || 'Discussion',
            createdAt: msg.createdAt || chat.updatedAt || 0
          });
        } else if (/^#{1,3}\s+.+/m.test(txt) && txt.length >= 360) {
          const h1 = txt.match(/^#{1,3}\s+(.+)$/m);
          out.push({
            id: msg.id + '_doc',
            kind: 'doc',
            lang: 'markdown',
            title: h1 ? h1[1].replace(/[*`]/g, '').trim() : ('Document · ' + (chat.title || 'Discussion')),
            preview: txt.replace(/^#+\s+/gm, '').slice(0, 120) + '…',
            content: txt,
            chatId: chat.id,
            chatTitle: chat.title || 'Discussion',
            createdAt: msg.createdAt || chat.updatedAt || 0
          });
        }
      });
    });
    return out.sort(function (a, b) { return b.createdAt - a.createdAt; });
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      splitThinking: splitThinking,
      renderMarkdown: renderMarkdown,
      highlightCode: highlightCode,
      formatMathExpr: formatMathExpr,
      formatBytes: formatBytes,
      extractCodeBlocks: extractCodeBlocks,
      extractArtifacts: extractArtifacts
    };
  }
  if (typeof document === 'undefined') return;

  /* ==================== Browser Application State ==================== */

  const STORAGE_CHATS_KEY = 'mali_llm_chats_v1';
  const STORAGE_SETTINGS_KEY = 'mali_llm_settings_v3';
  const LEGACY_SETTINGS_KEYS = ['mali_llm_settings_v2', 'mali_llm_settings_v1'];

  const DEFAULT_SETTINGS = {
    theme: 'dark',
    font: 'sans',
    enterToSend: true,
    showStats: true,
    think: true,
    systemPrompt: '',
    temperature: 0.7,
    top_p: 0.95,
    top_k: 0,
    repeat_penalty: 1.05,
    presence_penalty: 0.0,
    max_tokens: 1024,
    ctx: 4096,
    sidebarCollapsed: false
  };

  const state = {
    view: 'chat',
    conversations: [],
    projects: [],
    activeChatId: null,
    activeProjectId: null,
    attachments: [],
    models: [],
    activeModelId: '',
    activeBackend: 'gpu',
    serverCtx: 4096,
    deviceName: 'Mali-G720 MC7',
    hasSdot: false,
    gpuMb: 0,
    online: false,
    switchingModel: false,
    streaming: false,
    abortCtrl: null,
    speakingMsgId: null,
    dictating: false,
    recognition: null,
    voiceOpen: false,
    voiceListening: false,
    voiceSpeaking: false,
    searchQuery: '',
    codeSearchQuery: '',
    codeLangFilter: 'all',
    modelSearchQuery: '',
    pickerFocusIdx: 0,
    pickerOpen: false,
    plusOpen: false,
    ctxMenuChatId: null,
    editingMsgIdx: -1,
    editingProjectId: null,
    activeArtifact: null,
    settings: Object.assign({}, DEFAULT_SETTINGS),
    codeRegistry: new Map(),
    autoScroll: true,
    rafPending: false,
    saveTimer: null
  };

  const $ = function (id) { return document.getElementById(id); };

  const dom = {
    app: $('app'),
    metaThemeColor: $('metaThemeColor'),
    sidebar: $('sidebar'),
    sidebarScrim: $('sidebarScrim'),
    brandNewBtn: $('brandNewBtn'),
    sidebarCollapseBtn: $('sidebarCollapseBtn'),
    sidebarOpenBtn: $('sidebarOpenBtn'),
    topbar: $('topbar'),
    chatTitleBtn: $('chatTitleBtn'),
    chatTitleText: $('chatTitleText'),
    topbarNewBtn: $('topbarNewBtn'),
    topbarMenuBtn: $('topbarMenuBtn'),
    newChatBtn: $('newChatBtn'),
    railSearchBtn: $('railSearchBtn'),
    chatSearchInput: $('chatSearchInput'),
    chatSearchClear: $('chatSearchClear'),
    sidebarModelsBtn: $('sidebarModelsBtn'),
    sidebarModelCount: $('sidebarModelCount'),
    chatListScroll: $('chatListScroll'),
    hwStatusBtn: $('hwStatusBtn'),
    hwDot: $('hwDot'),
    hwDeviceLabel: $('hwDeviceLabel'),
    hwMemLabel: $('hwMemLabel'),
    sidebarSettingsBtn: $('sidebarSettingsBtn'),
    themeToggleBtn: $('themeToggleBtn'),
    themeIconSun: $('themeIconSun'),
    themeIconMoon: $('themeIconMoon'),

    viewChat: $('viewChat'),
    viewProjects: $('viewProjects'),
    viewCode: $('viewCode'),
    viewArtifacts: $('viewArtifacts'),
    bottomNav: $('bottomNav'),

    activeProjectBar: $('activeProjectBar'),
    activeProjectName: $('activeProjectName'),
    clearActiveProjectBtn: $('clearActiveProjectBtn'),
    threadScroll: $('threadScroll'),
    emptyHero: $('emptyHero'),
    heroGreeting: $('heroGreeting'),
    starterChips: $('starterChips'),
    messagesList: $('messagesList'),
    scrollBottomBtn: $('scrollBottomBtn'),

    composerRegion: $('composerRegion'),
    composerBanner: $('composerBanner'),
    composerBannerText: $('composerBannerText'),
    attachmentsRow: $('attachmentsRow'),
    composerCard: $('composerCard'),
    promptInput: $('promptInput'),
    composerPlusBtn: $('composerPlusBtn'),
    thinkToggleBtn: $('thinkToggleBtn'),
    modelPickerBtn: $('modelPickerBtn'),
    pickerStatusDot: $('pickerStatusDot'),
    pickerModelName: $('pickerModelName'),
    pickerBackendBadge: $('pickerBackendBadge'),
    micBtn: $('micBtn'),
    voiceModeBtn: $('voiceModeBtn'),
    sendBtn: $('sendBtn'),
    sendIconArrow: $('sendIconArrow'),
    sendIconStop: $('sendIconStop'),
    fileAttachInput: $('fileAttachInput'),

    newProjectBtn: $('newProjectBtn'),
    projectsGrid: $('projectsGrid'),
    newCodeChatBtn: $('newCodeChatBtn'),
    codeSearchInput: $('codeSearchInput'),
    codeLangPills: $('codeLangPills'),
    codeSnippetsList: $('codeSnippetsList'),
    artifactsGrid: $('artifactsGrid'),

    plusMenuBackdrop: $('plusMenuBackdrop'),
    plusMenuSheet: $('plusMenuSheet'),
    plusThinkState: $('plusThinkState'),
    plusModelSub: $('plusModelSub'),

    modelPickerBackdrop: $('modelPickerBackdrop'),
    modelPickerPopover: $('modelPickerPopover'),
    modelSearchInput: $('modelSearchInput'),
    pickerBackendSeg: $('pickerBackendSeg'),
    pickerCtxSelect: $('pickerCtxSelect'),
    pickerGpuStat: $('pickerGpuStat'),
    modelPickerList: $('modelPickerList'),

    contextMenu: $('contextMenu'),
    ctxDangerSep: $('ctxDangerSep'),
    ctxDeleteItem: $('ctxDeleteItem'),

    voiceOverlay: $('voiceOverlay'),
    voiceModelPill: $('voiceModelPill'),
    voiceCloseBtn: $('voiceCloseBtn'),
    voiceOrb: $('voiceOrb'),
    voiceStatusLabel: $('voiceStatusLabel'),
    voiceTranscript: $('voiceTranscript'),
    voiceToggleListenBtn: $('voiceToggleListenBtn'),
    voiceStopSpeakBtn: $('voiceStopSpeakBtn'),

    projectBackdrop: $('projectBackdrop'),
    projectModalTitle: $('projectModalTitle'),
    projectCloseBtn: $('projectCloseBtn'),
    projectNameInput: $('projectNameInput'),
    projectDescInput: $('projectDescInput'),
    projectModelSelect: $('projectModelSelect'),
    projectSysInput: $('projectSysInput'),
    projectCancelBtn: $('projectCancelBtn'),
    projectSaveBtn: $('projectSaveBtn'),

    artifactBackdrop: $('artifactBackdrop'),
    artifactModalTitle: $('artifactModalTitle'),
    artifactCopyBtn: $('artifactCopyBtn'),
    artifactDownloadBtn: $('artifactDownloadBtn'),
    artifactCloseBtn: $('artifactCloseBtn'),
    artifactPreviewBody: $('artifactPreviewBody'),

    settingsBackdrop: $('settingsBackdrop'),
    settingsCloseBtn: $('settingsCloseBtn'),
    settingThemeSeg: $('settingThemeSeg'),
    settingFontSeg: $('settingFontSeg'),
    settingEnterSend: $('settingEnterSend'),
    settingShowStats: $('settingShowStats'),
    settingSystemPrompt: $('settingSystemPrompt'),
    settingTemp: $('settingTemp'),
    settingTopP: $('settingTopP'),
    settingTopK: $('settingTopK'),
    settingRepeatPen: $('settingRepeatPen'),
    settingMaxTokens: $('settingMaxTokens'),
    settingPresencePen: $('settingPresencePen'),
    valTemp: $('valTemp'),
    valTopP: $('valTopP'),
    valTopK: $('valTopK'),
    valRepeatPen: $('valRepeatPen'),
    valMaxTokens: $('valMaxTokens'),
    valPresencePen: $('valPresencePen'),
    resetSamplingBtn: $('resetSamplingBtn'),
    settingCtxSelect: $('settingCtxSelect'),
    resetKvBtn: $('resetKvBtn'),
    engineTelemetryBox: $('engineTelemetryBox'),
    exportAllBtn: $('exportAllBtn'),
    clearAllChatsBtn: $('clearAllChatsBtn'),

    dialogBackdrop: $('dialogBackdrop'),
    dialogTitle: $('dialogTitle'),
    dialogMessage: $('dialogMessage'),
    dialogInput: $('dialogInput'),
    dialogCloseBtn: $('dialogCloseBtn'),
    dialogCancelBtn: $('dialogCancelBtn'),
    dialogConfirmBtn: $('dialogConfirmBtn'),

    toastStack: $('toastStack')
  };

  /* ==================== Utilities ==================== */

  function uid(prefix) {
    return (prefix || 'c') + '_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 8);
  }

  function isMobileViewport() {
    return window.innerWidth <= 860;
  }

  function showToast(message, isError) {
    const el = document.createElement('div');
    el.className = 'toast' + (isError ? ' is-error' : '');
    el.textContent = message;
    dom.toastStack.appendChild(el);
    setTimeout(function () {
      el.style.opacity = '0';
      el.style.transition = 'opacity 180ms ease';
      setTimeout(function () { el.remove(); }, 200);
    }, isError ? 4200 : 2500);
  }

  function copyToClipboard(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(function () { return fallbackCopy(text); });
    }
    return fallbackCopy(text);
  }

  function fallbackCopy(text) {
    return new Promise(function (resolve, reject) {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        ta.remove();
        resolve();
      } catch (e) { reject(e); }
    });
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime || 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function getActiveChat() {
    if (!state.activeChatId) return null;
    for (let i = 0; i < state.conversations.length; i++) {
      if (state.conversations[i].id === state.activeChatId) return state.conversations[i];
    }
    return null;
  }

  function getProjectById(id) {
    if (!id) return null;
    for (let i = 0; i < state.projects.length; i++) {
      if (state.projects[i].id === id) return state.projects[i];
    }
    return null;
  }

  function getModelById(id) {
    for (let i = 0; i < state.models.length; i++) {
      if (state.models[i].id === id) return state.models[i];
    }
    return null;
  }

  function currentSelectedModelId() {
    const chat = getActiveChat();
    if (chat && chat.modelId && getModelById(chat.modelId)) return chat.modelId;
    const proj = getProjectById(state.activeProjectId);
    if (proj && proj.modelId && getModelById(proj.modelId)) return proj.modelId;
    if (state.activeModelId) return state.activeModelId;
    const avail = state.models.find(function (m) { return m.available; });
    return avail ? avail.id : '';
  }

  function currentSelectedBackend() {
    const chat = getActiveChat();
    const mid = currentSelectedModelId();
    const model = getModelById(mid);
    const wanted = (chat && chat.backend) ? chat.backend : state.activeBackend;
    if (wanted === 'cpu' && model && !model.supports_cpu) return 'gpu';
    return wanted || 'gpu';
  }

  /* ==================== Theme & Settings ==================== */

  function resolveTheme(pref) {
    if (pref === 'dark' || pref === 'light') return pref;
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) return 'dark';
    return 'light';
  }

  function applySettings() {
    const effTheme = resolveTheme(state.settings.theme);
    document.documentElement.setAttribute('data-theme', effTheme);
    document.documentElement.setAttribute('data-font', state.settings.font === 'serif' ? 'serif' : 'sans');
    dom.metaThemeColor.setAttribute('content', effTheme === 'dark' ? '#07090D' : '#E8EDF2');

    dom.themeIconSun.hidden = (effTheme === 'light');
    dom.themeIconMoon.hidden = (effTheme === 'dark');

    dom.thinkToggleBtn.classList.toggle('is-active', !!state.settings.think);
    dom.thinkToggleBtn.setAttribute('aria-pressed', state.settings.think ? 'true' : 'false');
    dom.plusThinkState.textContent = state.settings.think ? 'Activée' : 'Désactivée';

    if (!isMobileViewport()) {
      dom.app.classList.toggle('sidebar-collapsed', !!state.settings.sidebarCollapsed);
    }
    syncSettingsUI();
  }

  function loadLocalSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
      if (raw) {
        state.settings = Object.assign({}, DEFAULT_SETTINGS, JSON.parse(raw));
        return;
      }
      for (let i = 0; i < LEGACY_SETTINGS_KEYS.length; i++) {
        const leg = localStorage.getItem(LEGACY_SETTINGS_KEYS[i]);
        if (leg) {
          const parsed = JSON.parse(leg);
          state.settings = Object.assign({}, DEFAULT_SETTINGS, parsed, { theme: 'dark', font: 'sans' });
          saveSettings();
          return;
        }
      }
    } catch (_) {}
  }

  function saveSettings() {
    try { localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(state.settings)); } catch (_) {}
  }

  /* ==================== Dual Persistence (localStorage + Server) ==================== */

  function loadLocalData() {
    try {
      const raw = localStorage.getItem(STORAGE_CHATS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed.conversations)) state.conversations = parsed.conversations;
        if (Array.isArray(parsed.projects)) state.projects = parsed.projects;
      }
    } catch (_) {}
  }

  function persistAll() {
    const payload = JSON.stringify({
      version: 2,
      updatedAt: Date.now(),
      conversations: state.conversations,
      projects: state.projects
    });
    try { localStorage.setItem(STORAGE_CHATS_KEY, payload); } catch (_) {}

    if (state.saveTimer) clearTimeout(state.saveTimer);
    state.saveTimer = setTimeout(function () {
      fetch('/api/chats', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: payload
      }).catch(function () {});
    }, 360);
  }

  async function syncServerData() {
    try {
      const r = await fetch('/api/chats');
      if (!r.ok) return;
      const data = await r.json();
      if (!data) return;

      if (Array.isArray(data.conversations)) {
        const byId = new Map();
        state.conversations.forEach(function (c) { byId.set(c.id, c); });
        data.conversations.forEach(function (c) {
          if (!c || !c.id) return;
          const ex = byId.get(c.id);
          if (!ex || (c.updatedAt || 0) > (ex.updatedAt || 0)) byId.set(c.id, c);
        });
        state.conversations = Array.from(byId.values()).sort(function (a, b) {
          return (b.updatedAt || 0) - (a.updatedAt || 0);
        });
      }
      if (Array.isArray(data.projects)) {
        const pMap = new Map();
        state.projects.forEach(function (p) { pMap.set(p.id, p); });
        data.projects.forEach(function (p) {
          if (!p || !p.id) return;
          const ex = pMap.get(p.id);
          if (!ex || (p.updatedAt || 0) > (ex.updatedAt || 0)) pMap.set(p.id, p);
        });
        state.projects = Array.from(pMap.values()).sort(function (a, b) {
          return (b.updatedAt || 0) - (a.updatedAt || 0);
        });
      }
      renderSidebar();
      if (state.view === 'projects') renderProjectsView();
      else if (state.view === 'code') renderCodeView();
      else if (state.view === 'artifacts') renderArtifactsView();
    } catch (_) {}
  }

  /* ==================== Backend Discovery & Model Switching ==================== */

  async function fetchModelsAndHealth() {
    try {
      const [mRes, hRes] = await Promise.all([fetch('/api/models'), fetch('/health')]);
      if (mRes.ok) {
        const mData = await mRes.json();
        state.models = Array.isArray(mData.models) ? mData.models : [];
        state.activeModelId = mData.active_model || '';
        state.activeBackend = mData.active_backend || 'gpu';
        state.serverCtx = mData.ctx || state.settings.ctx || 4096;
        state.deviceName = mData.device || state.deviceName;
        state.hasSdot = !!mData.sdot;
        state.gpuMb = Number(mData.gpu_mb || 0);
      }
      if (hRes.ok) {
        const hData = await hRes.json();
        state.online = (hData.status === 'ok');
        if (hData.device) state.deviceName = hData.device;
        if (typeof hData.gpu_mb === 'number') state.gpuMb = hData.gpu_mb;
        if (hData.model_id) state.activeModelId = hData.model_id;
        if (hData.backend) state.activeBackend = hData.backend;
        if (hData.max_seq_len) state.serverCtx = hData.max_seq_len;
      }
    } catch (_) {
      state.online = false;
    }

    updateHardwareIndicators();
    updateModelLabels();
    if (state.pickerOpen) renderModelPickerList();
  }

  function updateHardwareIndicators() {
    const availCount = state.models.filter(function (m) { return m.available; }).length;
    dom.sidebarModelCount.textContent = String(availCount);
    dom.hwDot.className = 'status-dot ' + (state.online ? 'is-online' : 'is-error');
    dom.hwDeviceLabel.textContent = state.deviceName || 'mali-llm';

    const activeModel = getModelById(state.activeModelId);
    if (!state.online) {
      dom.hwMemLabel.textContent = 'Serveur hors ligne';
    } else if (state.activeBackend === 'cpu') {
      dom.hwMemLabel.textContent = 'CPU · ' + state.serverCtx + ' ctx';
    } else {
      dom.hwMemLabel.textContent = formatGpuMb(state.gpuMb) + (state.hasSdot ? ' · SDOT' : '');
    }

    dom.pickerGpuStat.textContent = state.activeBackend === 'cpu' ? 'CPU' : formatGpuMb(state.gpuMb);
    if (dom.pickerCtxSelect) dom.pickerCtxSelect.value = String(state.settings.ctx || state.serverCtx || 4096);

    dom.engineTelemetryBox.textContent =
      'Appareil   : ' + (state.deviceName || 'Inconnu') + '\n' +
      'Modèle     : ' + (activeModel ? activeModel.name + ' (' + activeModel.format + ')' : 'Aucun') + '\n' +
      'Backend    : ' + (state.activeBackend === 'cpu' ? 'ARM64 CPU' : 'Vulkan 1.3' + (state.hasSdot ? ' + SDOT INT8' : '')) + '\n' +
      'Mémoire GPU: ' + formatGpuMb(state.gpuMb) + '\n' +
      'Contexte   : ' + state.serverCtx + ' tokens\n' +
      'Disponibles: ' + availCount + ' / ' + state.models.length + ' modèles locaux';
  }

  function updateModelLabels() {
    const mid = currentSelectedModelId();
    const backend = currentSelectedBackend();
    const model = getModelById(mid);
    const label = model ? model.name : (mid || 'Aucun modèle');

    dom.pickerModelName.textContent = label;
    dom.plusModelSub.textContent = label;
    dom.voiceModelPill.textContent = label;
    dom.pickerBackendBadge.hidden = (backend !== 'cpu');
    dom.pickerStatusDot.hidden = !(state.switchingModel || state.streaming);

    dom.pickerBackendSeg.querySelectorAll('.seg-btn').forEach(function (btn) {
      const b = btn.getAttribute('data-backend');
      btn.classList.toggle('is-active', b === backend);
      if (b === 'cpu') btn.disabled = !!(model && !model.supports_cpu);
    });
  }

  function setComposerBanner(text) {
    if (!text) { dom.composerBanner.hidden = true; return; }
    dom.composerBannerText.textContent = text;
    dom.composerBanner.hidden = false;
  }

  async function selectModel(modelId, backendOverride, ctxOverride) {
    const target = getModelById(modelId);
    if (!target || !target.available) {
      showToast((target && target.unavail_reason) || 'Modèle indisponible localement', true);
      return false;
    }
    if (state.streaming) {
      showToast('Arrêtez la génération en cours avant de changer de modèle.', true);
      return false;
    }

    const desiredBackend = backendOverride || currentSelectedBackend();
    const finalBackend = (desiredBackend === 'cpu' && !target.supports_cpu) ? 'gpu' : desiredBackend;
    const finalCtx = ctxOverride || state.settings.ctx || state.serverCtx || 4096;

    const chat = getActiveChat();
    if (chat) {
      chat.modelId = modelId;
      chat.backend = finalBackend;
      chat.updatedAt = Date.now();
      persistAll();
    }

    if (state.activeModelId === modelId && state.activeBackend === finalBackend && state.serverCtx === finalCtx) {
      updateModelLabels();
      closeModelPicker();
      return true;
    }

    state.switchingModel = true;
    updateModelLabels();
    setComposerBanner('Chargement de ' + target.name + ' (' + (finalBackend === 'cpu' ? 'CPU' : 'Vulkan GPU') + ')…');
    closeModelPicker();

    try {
      const res = await fetch('/api/models/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelId, backend: finalBackend, ctx: finalCtx })
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || 'Échec du chargement');

      state.activeModelId = data.model_id || modelId;
      state.activeBackend = data.backend || finalBackend;
      state.serverCtx = data.ctx || finalCtx;
      state.gpuMb = Number(data.gpu_mb || 0);
      if (data.device) state.deviceName = data.device;
      state.online = true;

      await fetchModelsAndHealth();
      const loadSec = data.load_ms ? (data.load_ms / 1000).toFixed(2) + ' s' : '';
      showToast(target.name + ' prêt' + (loadSec ? ' (' + loadSec + ')' : ''));
      return true;
    } catch (err) {
      showToast('Erreur modèle : ' + err.message, true);
      return false;
    } finally {
      state.switchingModel = false;
      setComposerBanner('');
      updateModelLabels();
    }
  }

  /* ==================== Bottom Navigation Views ==================== */

  function switchView(viewName) {
    state.view = viewName;
    dom.app.setAttribute('data-view', viewName);

    dom.viewChat.hidden = (viewName !== 'chat');
    dom.viewProjects.hidden = (viewName !== 'projects');
    dom.viewCode.hidden = (viewName !== 'code');
    dom.viewArtifacts.hidden = (viewName !== 'artifacts');

    dom.bottomNav.querySelectorAll('.bnav-item').forEach(function (btn) {
      const active = btn.getAttribute('data-nav') === viewName;
      btn.classList.toggle('is-active', active);
      if (active) btn.setAttribute('aria-current', 'page');
      else btn.removeAttribute('aria-current');
    });

    updateTopbarTitle();
    if (viewName === 'projects') renderProjectsView();
    else if (viewName === 'code') renderCodeView();
    else if (viewName === 'artifacts') renderArtifactsView();
    else if (viewName === 'chat' && state.autoScroll) scrollToBottom(false);
  }

  function updateTopbarTitle() {
    if (state.view === 'projects') { dom.chatTitleText.textContent = 'Projets'; return; }
    if (state.view === 'code') { dom.chatTitleText.textContent = 'Code'; return; }
    if (state.view === 'artifacts') { dom.chatTitleText.textContent = 'Artéfacts'; return; }
    const chat = getActiveChat();
    dom.chatTitleText.textContent = chat ? (chat.title || 'Nouvelle discussion') : 'mali-llm';
  }

  /* ==================== Sidebar & Conversation History ==================== */

  function dateGroupLabel(ts) {
    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const t = ts || 0;
    if (t >= startToday) return "Aujourd'hui";
    if (t >= startToday - 86400000) return 'Hier';
    if (t >= startToday - 7 * 86400000) return '7 derniers jours';
    return 'Plus ancien';
  }

  function renderSidebar() {
    const q = state.searchQuery.trim().toLowerCase();
    dom.chatSearchClear.hidden = !q;

    const filtered = state.conversations.filter(function (c) {
      if (!q) return true;
      if ((c.title || '').toLowerCase().includes(q)) return true;
      return (c.messages || []).some(function (m) { return (m.content || '').toLowerCase().includes(q); });
    });

    dom.chatListScroll.innerHTML = '';
    if (filtered.length === 0) {
      const hint = document.createElement('div');
      hint.className = 'sidebar-empty-hint';
      hint.textContent = q ? 'Aucune conversation trouvée.' : 'Vos discussions apparaîtront ici.';
      dom.chatListScroll.appendChild(hint);
      return;
    }

    const order = ["Aujourd'hui", 'Hier', '7 derniers jours', 'Plus ancien'];
    const groups = new Map();
    order.forEach(function (g) { groups.set(g, []); });
    filtered.forEach(function (c) { groups.get(dateGroupLabel(c.updatedAt || c.createdAt)).push(c); });

    order.forEach(function (gName) {
      const list = groups.get(gName);
      if (!list || list.length === 0) return;
      const sec = document.createElement('div');
      sec.className = 'chat-group';
      const lbl = document.createElement('div');
      lbl.className = 'chat-group-label';
      lbl.textContent = gName;
      sec.appendChild(lbl);

      list.forEach(function (c) {
        const row = document.createElement('div');
        row.className = 'chat-item' + (c.id === state.activeChatId ? ' is-active' : '');
        row.setAttribute('role', 'listitem');
        row.setAttribute('tabindex', '0');
        if (c.id === state.activeChatId) row.setAttribute('aria-current', 'page');
        row.dataset.chatId = c.id;

        const titleSpan = document.createElement('span');
        titleSpan.className = 'chat-item-title';
        titleSpan.textContent = c.title || 'Nouvelle discussion';
        titleSpan.title = c.title || 'Nouvelle discussion';

        const moreBtn = document.createElement('button');
        moreBtn.type = 'button';
        moreBtn.className = 'chat-item-more';
        moreBtn.setAttribute('aria-label', 'Options');
        moreBtn.innerHTML = '<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor"><circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/></svg>';
        moreBtn.addEventListener('click', function (ev) {
          ev.stopPropagation();
          openContextMenu(c.id, moreBtn);
        });

        row.addEventListener('click', function () { openChat(c.id); closeMobileDrawer(); });
        row.addEventListener('keydown', function (ev) {
          if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openChat(c.id); closeMobileDrawer(); }
        });

        row.appendChild(titleSpan);
        row.appendChild(moreBtn);
        sec.appendChild(row);
      });
      dom.chatListScroll.appendChild(sec);
    });
  }

  function startNewChat(projectIdOpt, sysPromptHint) {
    if (state.streaming) stopGeneration();
    stopSpeech();
    state.activeChatId = null;
    state.editingMsgIdx = -1;
    state.attachments = [];
    renderAttachments();
    if (projectIdOpt !== undefined) state.activeProjectId = projectIdOpt;

    dom.app.classList.add('is-empty');
    dom.emptyHero.hidden = false;
    dom.messagesList.hidden = true;
    dom.messagesList.innerHTML = '';
    dom.scrollBottomBtn.hidden = true;
    dom.promptInput.placeholder = 'Demander à mali-llm…';

    updateActiveProjectBar();
    switchView('chat');
    updateModelLabels();
    updateComposerRightButtons();
    renderSidebar();
    closeMobileDrawer();
    fetch('/api/reset', { method: 'POST' }).catch(function () {});

    if (sysPromptHint) {
      dom.promptInput.placeholder = sysPromptHint;
    }
    if (!isMobileViewport()) dom.promptInput.focus();
  }

  function openChat(chatId) {
    if (state.streaming) stopGeneration();
    stopSpeech();
    const chat = state.conversations.find(function (c) { return c.id === chatId; });
    if (!chat) return;
    state.activeChatId = chat.id;
    state.activeProjectId = chat.projectId || null;
    state.editingMsgIdx = -1;
    state.autoScroll = true;
    updateActiveProjectBar();
    switchView('chat');
    renderSidebar();
    renderThread();
    updateModelLabels();
    scrollToBottom(false);
  }

  function updateActiveProjectBar() {
    const proj = getProjectById(state.activeProjectId);
    if (!proj) {
      dom.activeProjectBar.hidden = true;
      return;
    }
    dom.activeProjectName.textContent = 'Projet · ' + proj.name;
    dom.activeProjectBar.hidden = false;
  }

  function ensureActiveChat(firstPrompt) {
    let chat = getActiveChat();
    if (chat) return chat;
    const rawTitle = String(firstPrompt || '').replace(/\s+/g, ' ').trim();
    const title = rawTitle.length > 48 ? rawTitle.slice(0, 48) + '…' : (rawTitle || 'Nouvelle discussion');
    chat = {
      id: uid('c'),
      title: title,
      projectId: state.activeProjectId || null,
      modelId: currentSelectedModelId(),
      backend: currentSelectedBackend(),
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: []
    };
    state.conversations.unshift(chat);
    state.activeChatId = chat.id;
    persistAll();
    renderSidebar();
    updateTopbarTitle();
    return chat;
  }

  function duplicateChat(chatId) {
    const src = state.conversations.find(function (c) { return c.id === chatId; });
    if (!src) return;
    const copy = JSON.parse(JSON.stringify(src));
    copy.id = uid('c');
    copy.title = (src.title || 'Discussion') + ' (copie)';
    copy.createdAt = Date.now();
    copy.updatedAt = Date.now();
    state.conversations.unshift(copy);
    persistAll();
    openChat(copy.id);
    showToast('Conversation dupliquée');
  }

  function exportChatMarkdown(chatId) {
    const chat = state.conversations.find(function (c) { return c.id === chatId; });
    if (!chat) return;
    const lines = [
      '# ' + (chat.title || 'Conversation mali-llm'), '',
      '- Modèle : ' + (chat.modelId || 'local'),
      '- Date : ' + new Date(chat.updatedAt || Date.now()).toLocaleString('fr-FR'), ''
    ];
    (chat.messages || []).forEach(function (m) {
      lines.push('---', '', m.role === 'user' ? '### Utilisateur' : '### Assistant (' + (m.modelName || chat.modelId || 'mali-llm') + ')', '', m.content || '', '');
    });
    downloadFile((chat.title || 'conversation').replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 48) + '.md', lines.join('\n'), 'text/markdown');
    showToast('Export Markdown téléchargé');
  }

  function startInlineRename(chatId) {
    const chat = state.conversations.find(function (c) { return c.id === chatId; });
    if (!chat) return;
    if (isMobileViewport()) { openRenameDialog(chat); return; }
    const rows = dom.chatListScroll.querySelectorAll('.chat-item');
    let row = null;
    for (let i = 0; i < rows.length; i++) {
      if (rows[i].dataset.chatId === chatId) { row = rows[i]; break; }
    }
    const titleEl = row ? row.querySelector('.chat-item-title') : null;
    if (!titleEl) { openRenameDialog(chat); return; }

    const inp = document.createElement('input');
    inp.type = 'text';
    inp.className = 'chat-rename-inline';
    inp.value = chat.title || '';
    inp.maxLength = 120;
    titleEl.replaceWith(inp);
    inp.focus();
    inp.select();

    let done = false;
    function commit() {
      if (done) return;
      done = true;
      const val = inp.value.trim();
      if (val) {
        chat.title = val;
        chat.updatedAt = Date.now();
        persistAll();
        updateTopbarTitle();
      }
      renderSidebar();
    }
    inp.addEventListener('blur', commit);
    inp.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter') { ev.preventDefault(); commit(); }
      else if (ev.key === 'Escape') { done = true; renderSidebar(); }
    });
    inp.addEventListener('click', function (ev) { ev.stopPropagation(); });
  }

  /* ==================== Thread Rendering & Real Message Actions ==================== */

  function renderThread() {
    const chat = getActiveChat();
    if (!chat || !chat.messages || chat.messages.length === 0) {
      dom.app.classList.add('is-empty');
      dom.emptyHero.hidden = false;
      dom.messagesList.hidden = true;
      dom.promptInput.placeholder = 'Demander à mali-llm…';
      updateTopbarTitle();
      return;
    }

    dom.app.classList.remove('is-empty');
    dom.emptyHero.hidden = true;
    dom.messagesList.hidden = false;
    dom.promptInput.placeholder = 'Répondre…';
    updateTopbarTitle();

    state.codeRegistry.clear();
    dom.messagesList.innerHTML = '';

    chat.messages.forEach(function (msg, idx) {
      dom.messagesList.appendChild(buildMessageElement(msg, idx, idx === chat.messages.length - 1));
    });
  }

  function buildMessageElement(msg, idx, isLast) {
    const row = document.createElement('article');
    row.className = 'msg-row ' + (msg.role === 'user' ? 'msg-row-user' : 'msg-row-assistant') + (isLast ? ' is-last' : '');
    row.dataset.msgIdx = String(idx);

    if (msg.role === 'user') {
      if (state.editingMsgIdx === idx) {
        const box = document.createElement('div');
        box.className = 'user-edit-box';
        const ta = document.createElement('textarea');
        ta.className = 'user-edit-textarea';
        ta.value = msg.content || '';
        box.appendChild(ta);

        const acts = document.createElement('div');
        acts.className = 'user-edit-actions';
        const cancelBtn = document.createElement('button');
        cancelBtn.type = 'button';
        cancelBtn.className = 'btn-secondary btn-sm';
        cancelBtn.textContent = 'Annuler';
        cancelBtn.addEventListener('click', function () { state.editingMsgIdx = -1; renderThread(); });

        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'btn-primary btn-sm';
        saveBtn.textContent = 'Enregistrer';
        saveBtn.addEventListener('click', function () {
          const next = ta.value.trim();
          if (next) commitUserEdit(idx, next);
        });
        acts.appendChild(cancelBtn);
        acts.appendChild(saveBtn);
        box.appendChild(acts);
        row.appendChild(box);
        setTimeout(function () { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); }, 0);
        return row;
      }

      const bubble = document.createElement('div');
      bubble.className = 'user-bubble';
      bubble.textContent = msg.content || '';
      row.appendChild(bubble);

      const actions = document.createElement('div');
      actions.className = 'msg-actions';
      const copyBtn = makeSmallAction('Copier', svgCopy(), function () {
        copyToClipboard(msg.content || '').then(function () { flashCopiedBtn(copyBtn, true); });
      });
      const editBtn = makeSmallAction('Modifier', svgEdit(), function () {
        if (state.streaming) return;
        state.editingMsgIdx = idx;
        renderThread();
      });
      actions.appendChild(copyBtn);
      actions.appendChild(editBtn);
      row.appendChild(actions);
      return row;
    }

    // Assistant message — borderless directly on anthracite canvas, aligned left
    const body = document.createElement('div');
    body.className = 'assistant-body';
    fillAssistantBody(body, msg);
    row.appendChild(body);

    if (!msg.isStreaming) {
      const bar = document.createElement('div');
      bar.className = 'assistant-action-bar';

      const icons = document.createElement('div');
      icons.className = 'assistant-action-icons';

      // 1. Copy
      const copyBtn = makeIconAction('Copier', svgCopy(), function () {
        copyToClipboard(msg.content || '').then(function () {
          flashCopiedBtn(copyBtn, false);
          showToast('Réponse copiée');
        });
      });
      icons.appendChild(copyBtn);

      // 2. Share (real Android Web Share API + fallback)
      const shareBtn = makeIconAction('Partager', svgShare(), function () {
        shareMessage(msg);
      });
      icons.appendChild(shareBtn);

      // 3. Read Aloud (real Web Speech Synthesis TTS)
      const isSpeaking = (state.speakingMsgId === msg.id);
      const speakBtn = makeIconAction(isSpeaking ? 'Arrêter la lecture' : 'Lire à voix haute', isSpeaking ? svgSpeakerStop() : svgSpeaker(), function () {
        toggleSpeakMessage(msg);
      });
      if (isSpeaking) speakBtn.classList.add('is-active');
      icons.appendChild(speakBtn);

      // 4. Thumbs Up (real persisted feedback)
      const upBtn = makeIconAction('Utile', svgThumbUp(), function () {
        setMessageFeedback(msg, msg.feedback === 'up' ? null : 'up');
      });
      if (msg.feedback === 'up') upBtn.classList.add('is-active');
      icons.appendChild(upBtn);

      // 5. Thumbs Down (real persisted feedback)
      const downBtn = makeIconAction('À améliorer', svgThumbDown(), function () {
        setMessageFeedback(msg, msg.feedback === 'down' ? null : 'down');
      });
      if (msg.feedback === 'down') downBtn.classList.add('is-active');
      icons.appendChild(downBtn);

      // 6. Regenerate
      if (isLast) {
        const regenBtn = makeIconAction('Régénérer', svgRegen(), function () {
          regenerateLast();
        });
        icons.appendChild(regenBtn);
      }

      bar.appendChild(icons);

      if (state.settings.showStats && msg.stats && msg.stats.gen_tokens > 0) {
        const tel = document.createElement('span');
        tel.className = 'msg-telemetry';
        const parts = [];
        const modelLabel = msg.modelName || (getModelById(msg.modelId) ? getModelById(msg.modelId).name : '');
        if (modelLabel) parts.push(modelLabel);
        if (msg.stats.decode_tok_s > 0) parts.push(msg.stats.decode_tok_s.toFixed(1) + ' t/s');
        if (msg.stats.kv_reused > 0 && msg.stats.prompt_tokens > 0) {
          parts.push('KV ' + Math.round((msg.stats.kv_reused / msg.stats.prompt_tokens) * 100) + '%');
        }
        tel.textContent = parts.join(' · ');
        bar.appendChild(tel);
      }

      row.appendChild(bar);
    }

    return row;
  }

  function fillAssistantBody(container, msg) {
    container.innerHTML = '';

    if (msg.isStreaming && msg.statusText && !msg.think && !msg.content) {
      const st = document.createElement('div');
      st.className = 'gen-status-inline';
      st.innerHTML = '<span class="status-spark" aria-hidden="true">' + svgSpark(15) + '</span><span>' + escHtml(msg.statusText) + '</span>';
      container.appendChild(st);
      return;
    }

    if (msg.think) {
      const thinkWrap = document.createElement('div');
      const isOpen = !!msg.thinkOpen;
      thinkWrap.className = 'think-block' + (isOpen ? ' is-open' : '');

      const tBtn = document.createElement('button');
      tBtn.type = 'button';
      tBtn.className = 'think-toggle';
      const dur = msg.thinkMs ? ' · ' + (msg.thinkMs / 1000).toFixed(1) + ' s' : '';
      const lead = (msg.isStreaming && msg.isThinking)
        ? '<span class="think-pulse"></span>'
        : '<span class="think-icon" aria-hidden="true"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7.5v4.5l3 1.8"/></svg></span>';
      const lbl = (msg.isStreaming && msg.isThinking) ? 'Réflexion en cours…' : ('Réflexion' + dur);
      tBtn.innerHTML = lead + '<span>' + escHtml(lbl) + '</span><svg class="think-chevron" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>';

      const tBody = document.createElement('div');
      tBody.className = 'think-content';
      tBody.textContent = msg.think;

      tBtn.addEventListener('click', function () {
        msg.thinkOpen = !msg.thinkOpen;
        thinkWrap.classList.toggle('is-open', msg.thinkOpen);
      });

      thinkWrap.appendChild(tBtn);
      thinkWrap.appendChild(tBody);
      container.appendChild(thinkWrap);
      if (isOpen && msg.isStreaming && msg.isThinking) tBody.scrollTop = tBody.scrollHeight;
    }

    if (msg.error) {
      const errBox = document.createElement('div');
      errBox.className = 'msg-error-box';
      errBox.textContent = msg.error;
      container.appendChild(errBox);
      return;
    }

    if (msg.content) {
      const prose = document.createElement('div');
      prose.className = 'prose';
      prose.innerHTML = renderMarkdown(msg.content, state.codeRegistry) +
        (msg.isStreaming && !msg.isThinking ? '<span class="stream-caret" aria-hidden="true"></span>' : '');
      container.appendChild(prose);
    } else if (msg.isStreaming && !msg.think) {
      const st = document.createElement('div');
      st.className = 'gen-status-inline';
      st.innerHTML = '<span class="status-spark" aria-hidden="true">' + svgSpark(15) + '</span><span>Génération…</span>';
      container.appendChild(st);
    } else if (!msg.isStreaming && msg.think && !msg.content) {
      const note = document.createElement('div');
      note.className = 'gen-status-inline';
      note.textContent = 'Réflexion interrompue avant la réponse finale — dépliez le bloc ou augmentez « Tokens maximum ».';
      container.appendChild(note);
    }
  }

  function scheduleStreamingPatch() {
    if (state.rafPending) return;
    state.rafPending = true;
    requestAnimationFrame(function () {
      state.rafPending = false;
      const chat = getActiveChat();
      if (!chat || chat.messages.length === 0) return;
      const idx = chat.messages.length - 1;
      const msg = chat.messages[idx];
      const row = dom.messagesList.querySelector('.msg-row[data-msg-idx="' + idx + '"]');
      if (!row) renderThread();
      else {
        const body = row.querySelector('.assistant-body');
        if (body) fillAssistantBody(body, msg);
      }
      if (state.autoScroll) scrollToBottom(false);
    });
  }

  /* ==================== Real Share, TTS, Feedback, Dictation & Voice Mode ==================== */

  function shareMessage(msg) {
    const chat = getActiveChat();
    const title = chat ? chat.title : 'Réponse mali-llm';
    const text = msg.content || '';
    if (!text) return;
    if (navigator.share) {
      navigator.share({ title: title, text: text }).catch(function (err) {
        if (err && err.name !== 'AbortError') {
          copyToClipboard(text).then(function () { showToast('Texte copié pour partage'); });
        }
      });
    } else {
      copyToClipboard(text).then(function () { showToast('Réponse copiée dans le presse-papiers'); });
    }
  }

  function stopSpeech() {
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
    }
    const prev = state.speakingMsgId;
    state.speakingMsgId = null;
    state.voiceSpeaking = false;
    updateVoiceOverlayUI();
    if (prev) renderThread();
  }

  function toggleSpeakMessage(msg) {
    if (!window.speechSynthesis) {
      showToast('Synthèse vocale non disponible sur ce navigateur', true);
      return;
    }
    if (state.speakingMsgId === msg.id) {
      stopSpeech();
      return;
    }
    stopSpeech();
    const plain = String(msg.content || '')
      .replace(/```[\s\S]*?```/g, ' Bloc de code. ')
      .replace(/[#*_`~>\[\]]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (!plain) return;

    const utt = new SpeechSynthesisUtterance(plain);
    utt.lang = 'fr-FR';
    utt.onend = function () { state.speakingMsgId = null; renderThread(); };
    utt.onerror = function () { state.speakingMsgId = null; renderThread(); };
    state.speakingMsgId = msg.id;
    renderThread();
    window.speechSynthesis.speak(utt);
  }

  function setMessageFeedback(msg, value) {
    msg.feedback = value;
    const chat = getActiveChat();
    if (chat) {
      chat.updatedAt = Date.now();
      persistAll();
    }
    renderThread();
    if (value === 'up') showToast('Appréciation enregistrée');
    else if (value === 'down') showToast('Retour enregistré localement');
  }

  function getSpeechRecognitionCtor() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
  }

  function toggleDictation() {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      showToast('Dictée vocale non supportée par ce navigateur (utilisez Chrome Android)', true);
      return;
    }
    if (state.dictating && state.recognition) {
      state.recognition.stop();
      return;
    }
    const rec = new Ctor();
    rec.lang = 'fr-FR';
    rec.interimResults = true;
    rec.continuous = false;

    const baseText = dom.promptInput.value ? (dom.promptInput.value.trimEnd() + ' ') : '';
    let finalChunk = '';

    rec.onstart = function () {
      state.dictating = true;
      dom.micBtn.classList.add('is-recording');
    };
    rec.onresult = function (ev) {
      let interim = '';
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const t = ev.results[i][0].transcript;
        if (ev.results[i].isFinal) finalChunk += t;
        else interim += t;
      }
      dom.promptInput.value = baseText + finalChunk + interim;
      autoResizeTextarea();
      updateComposerRightButtons();
    };
    rec.onerror = function (ev) {
      if (ev.error && ev.error !== 'no-speech' && ev.error !== 'aborted') {
        showToast('Micro : ' + ev.error, true);
      }
    };
    rec.onend = function () {
      state.dictating = false;
      state.recognition = null;
      dom.micBtn.classList.remove('is-recording');
      updateComposerRightButtons();
    };

    state.recognition = rec;
    try { rec.start(); } catch (e) { showToast('Impossible de démarrer le micro', true); }
  }

  /* Hands-free Voice Mode Overlay */
  function openVoiceMode() {
    closePlusMenu();
    closeModelPicker();
    stopSpeech();
    state.voiceOpen = true;
    dom.voiceTranscript.textContent = '';
    dom.voiceOverlay.hidden = false;
    updateModelLabels();
    updateVoiceOverlayUI();
    if (getSpeechRecognitionCtor()) {
      startVoiceListening();
    } else {
      dom.voiceStatusLabel.textContent = 'Reconnaissance vocale indisponible sur ce navigateur';
    }
  }

  function closeVoiceMode() {
    state.voiceOpen = false;
    state.voiceListening = false;
    if (state.recognition) {
      try { state.recognition.abort(); } catch (_) {}
      state.recognition = null;
    }
    stopSpeech();
    dom.voiceOverlay.hidden = true;
  }

  function updateVoiceOverlayUI() {
    dom.voiceOrb.classList.toggle('is-listening', state.voiceListening);
    dom.voiceOrb.classList.toggle('is-speaking', state.voiceSpeaking);
    dom.voiceStopSpeakBtn.hidden = !(state.voiceSpeaking || state.streaming);
    if (state.voiceListening) {
      dom.voiceStatusLabel.textContent = 'Écoute en cours…';
      dom.voiceToggleListenBtn.textContent = 'Arrêter l\'écoute';
    } else if (state.streaming) {
      dom.voiceStatusLabel.textContent = 'mali-llm réfléchit…';
      dom.voiceToggleListenBtn.textContent = 'Parler';
    } else if (state.voiceSpeaking) {
      dom.voiceStatusLabel.textContent = 'Lecture de la réponse…';
      dom.voiceToggleListenBtn.textContent = 'Parler';
    } else {
      dom.voiceStatusLabel.textContent = 'Appuyez pour parler';
      dom.voiceToggleListenBtn.textContent = 'Parler';
    }
  }

  function startVoiceListening() {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      showToast('Reconnaissance vocale non disponible sur ce navigateur', true);
      return;
    }
    stopSpeech();
    if (state.voiceListening && state.recognition) {
      state.recognition.stop();
      return;
    }
    const rec = new Ctor();
    rec.lang = 'fr-FR';
    rec.interimResults = true;
    let transcript = '';

    rec.onstart = function () {
      state.voiceListening = true;
      dom.voiceTranscript.textContent = '';
      updateVoiceOverlayUI();
    };
    rec.onresult = function (ev) {
      let txt = '';
      for (let i = 0; i < ev.results.length; i++) txt += ev.results[i][0].transcript;
      transcript = txt.trim();
      dom.voiceTranscript.textContent = transcript;
    };
    rec.onerror = function (ev) {
      if (ev.error && ev.error !== 'no-speech' && ev.error !== 'aborted') {
        dom.voiceStatusLabel.textContent = 'Erreur micro : ' + ev.error;
      }
    };
    rec.onend = function () {
      state.voiceListening = false;
      state.recognition = null;
      updateVoiceOverlayUI();
      if (state.voiceOpen && transcript) {
        sendUserPrompt(transcript, true);
      }
    };
    state.recognition = rec;
    try { rec.start(); } catch (_) {}
  }

  function speakVoiceReply(text) {
    if (!state.voiceOpen || !window.speechSynthesis) return;
    const plain = String(text || '').replace(/```[\s\S]*?```/g, ' ').replace(/[#*_`~>\[\]]/g, ' ').replace(/\s+/g, ' ').trim();
    if (!plain) return;
    dom.voiceTranscript.textContent = plain;
    const utt = new SpeechSynthesisUtterance(plain);
    utt.lang = 'fr-FR';
    utt.onstart = function () { state.voiceSpeaking = true; updateVoiceOverlayUI(); };
    utt.onend = function () { state.voiceSpeaking = false; updateVoiceOverlayUI(); };
    utt.onerror = function () { state.voiceSpeaking = false; updateVoiceOverlayUI(); };
    window.speechSynthesis.speak(utt);
  }

  /* ==================== SVG Icons ==================== */

  function svgSpark(sz) {
    return '<svg viewBox="0 0 24 24" width="' + sz + '" height="' + sz + '" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3.5v17M3.5 12h17M6 6l12 12M18 6L6 18"/></svg>';
  }
  function svgCopy() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  }
  function svgCheck() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
  }
  function svgEdit() {
    return '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>';
  }
  function svgShare() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="5" r="2.5"/><circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="19" r="2.5"/><path d="M8.3 13.3l7.4 4.4M15.7 6.3l-7.4 4.4"/></svg>';
  }
  function svgSpeaker() {
    return '<svg viewBox="0 0 24 24" width="15.5" height="15.5" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.8 5.5a9 9 0 0 1 0 13"/></svg>';
  }
  function svgSpeakerStop() {
    return '<svg viewBox="0 0 24 24" width="15.5" height="15.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>';
  }
  function svgThumbUp() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3H14z"/><path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>';
  }
  function svgThumbDown() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3H10z"/><path d="M17 2h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"/></svg>';
  }
  function svgRegen() {
    return '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>';
  }

  function makeIconAction(label, iconSvg, onClick) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'msg-icon-btn';
    btn.title = label;
    btn.setAttribute('aria-label', label);
    btn.innerHTML = iconSvg;
    btn.addEventListener('click', onClick);
    return btn;
  }

  function makeSmallAction(label, iconSvg, onClick) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'action-btn';
    btn.innerHTML = iconSvg + '<span>' + label + '</span>';
    btn.addEventListener('click', onClick);
    return btn;
  }

  function flashCopiedBtn(btn, withText) {
    if (btn.classList.contains('is-copied')) return;
    const orig = btn.innerHTML;
    btn.classList.add('is-copied');
    btn.innerHTML = svgCheck() + (withText ? '<span>Copié</span>' : '');
    setTimeout(function () {
      btn.classList.remove('is-copied');
      btn.innerHTML = orig;
    }, 1500);
  }

  /* ==================== File Attachments ==================== */

  function renderAttachments() {
    dom.attachmentsRow.innerHTML = '';
    if (state.attachments.length === 0) {
      dom.attachmentsRow.hidden = true;
      updateComposerRightButtons();
      return;
    }
    dom.attachmentsRow.hidden = false;
    state.attachments.forEach(function (att, idx) {
      const chip = document.createElement('span');
      chip.className = 'attach-chip';
      chip.innerHTML = '<span>' + escHtml(att.name) + '</span>';
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'attach-remove';
      rm.setAttribute('aria-label', 'Retirer ' + att.name);
      rm.textContent = '×';
      rm.addEventListener('click', function () {
        state.attachments.splice(idx, 1);
        renderAttachments();
      });
      chip.appendChild(rm);
      dom.attachmentsRow.appendChild(chip);
    });
    updateComposerRightButtons();
  }

  function handleAttachFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    Array.from(fileList).slice(0, 4).forEach(function (file) {
      if (file.size > 128 * 1024) {
        showToast(file.name + ' dépasse 128 Ko (tronqué à 64 Ko)');
      }
      const reader = new FileReader();
      reader.onload = function () {
        const text = String(reader.result || '').slice(0, 65536);
        state.attachments.push({ name: file.name, content: text });
        renderAttachments();
      };
      reader.readAsText(file);
    });
    dom.fileAttachInput.value = '';
  }

  /* ==================== Composer Send / Voice Morph & SSE Streaming ==================== */

  function updateComposerRightButtons() {
    const hasInput = dom.promptInput.value.trim().length > 0 || state.attachments.length > 0;
    if (state.streaming) {
      dom.voiceModeBtn.hidden = true;
      dom.sendBtn.hidden = false;
      dom.sendBtn.classList.add('is-streaming');
      dom.sendIconArrow.hidden = true;
      dom.sendIconStop.hidden = false;
      dom.sendBtn.setAttribute('aria-label', 'Arrêter la génération');
    } else if (hasInput) {
      dom.voiceModeBtn.hidden = true;
      dom.sendBtn.hidden = false;
      dom.sendBtn.classList.remove('is-streaming');
      dom.sendIconArrow.hidden = false;
      dom.sendIconStop.hidden = true;
      dom.sendBtn.setAttribute('aria-label', 'Envoyer');
    } else {
      dom.sendBtn.hidden = true;
      dom.voiceModeBtn.hidden = false;
    }
  }

  function setStreamingUI(active) {
    state.streaming = active;
    updateComposerRightButtons();
    updateModelLabels();
    if (state.voiceOpen) updateVoiceOverlayUI();
  }

  function stopGeneration() {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      state.abortCtrl = null;
    }
  }

  function sendUserPrompt(textOverride, fromVoice) {
    if (state.streaming || state.switchingModel) return;
    let text = (typeof textOverride === 'string' ? textOverride : dom.promptInput.value).trim();
    if (!text && state.attachments.length === 0) return;

    if (state.attachments.length > 0 && !fromVoice) {
      const blocks = state.attachments.map(function (a) {
        return '[Fichier : ' + a.name + ']\n```\n' + a.content + '\n```';
      });
      text = blocks.join('\n\n') + (text ? ('\n\n' + text) : '');
      state.attachments = [];
      renderAttachments();
    }

    const chat = ensureActiveChat(text);
    chat.messages.push({ id: uid('m'), role: 'user', content: text, createdAt: Date.now() });
    chat.updatedAt = Date.now();

    if (!fromVoice) {
      dom.promptInput.value = '';
      autoResizeTextarea();
    }
    updateComposerRightButtons();
    persistAll();
    renderSidebar();
    runAssistantTurn(chat, !!fromVoice);
  }

  function commitUserEdit(msgIdx, newText) {
    const chat = getActiveChat();
    if (!chat || state.streaming) return;
    state.editingMsgIdx = -1;
    chat.messages = chat.messages.slice(0, msgIdx + 1);
    chat.messages[msgIdx].content = newText;
    chat.updatedAt = Date.now();
    persistAll();
    runAssistantTurn(chat, false);
  }

  function regenerateLast() {
    const chat = getActiveChat();
    if (!chat || state.streaming || chat.messages.length === 0) return;
    if (chat.messages[chat.messages.length - 1].role === 'assistant') chat.messages.pop();
    if (chat.messages.length === 0) return;
    chat.modelId = currentSelectedModelId();
    chat.backend = currentSelectedBackend();
    chat.updatedAt = Date.now();
    persistAll();
    runAssistantTurn(chat, false);
  }

  async function runAssistantTurn(chat, speakOnDone) {
    const modelId = chat.modelId || currentSelectedModelId();
    const backend = chat.backend || currentSelectedBackend();
    const modelObj = getModelById(modelId);

    const assistantMsg = {
      id: uid('m'),
      role: 'assistant',
      content: '',
      think: '',
      thinkMs: 0,
      thinkOpen: false,
      isThinking: false,
      isStreaming: true,
      statusText: 'Préparation du contexte…',
      modelId: modelId,
      modelName: modelObj ? modelObj.name : (modelId || 'mali-llm'),
      feedback: null,
      stats: null,
      error: '',
      createdAt: Date.now()
    };

    chat.messages.push(assistantMsg);
    state.autoScroll = true;
    renderThread();
    scrollToBottom(false);

    // Combine project system prompt + global system prompt
    const proj = getProjectById(chat.projectId || state.activeProjectId);
    const sysParts = [];
    if (proj && proj.systemPrompt && proj.systemPrompt.trim()) sysParts.push(proj.systemPrompt.trim());
    if (state.settings.systemPrompt && state.settings.systemPrompt.trim()) sysParts.push(state.settings.systemPrompt.trim());

    const apiMessages = [];
    if (sysParts.length > 0) apiMessages.push({ role: 'system', content: sysParts.join('\n\n') });
    for (let i = 0; i < chat.messages.length - 1; i++) {
      const m = chat.messages[i];
      if (m.role === 'user' || m.role === 'assistant') {
        apiMessages.push({ role: m.role, content: m.content || '' });
      }
    }

    const reqBody = {
      model: modelId,
      backend: backend,
      ctx: state.settings.ctx || state.serverCtx || 4096,
      messages: apiMessages,
      temperature: Number(state.settings.temperature),
      top_p: Number(state.settings.top_p),
      top_k: Number(state.settings.top_k),
      repeat_penalty: Number(state.settings.repeat_penalty),
      presence_penalty: Number(state.settings.presence_penalty),
      max_tokens: Number(state.settings.max_tokens),
      think: speakOnDone ? false : !!state.settings.think
    };

    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    setStreamingUI(true);

    let rawAccum = '';
    let implicitThink = !!(modelObj && modelObj.arch === 'MiniCPM5-2B' && reqBody.think);
    let thinkStartAt = 0;
    let thinkEnded = false;

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody),
        signal: ctrl.signal
      });
      if (!res.ok) {
        let errTxt = 'Erreur HTTP ' + res.status;
        try { const j = await res.json(); if (j && j.error) errTxt = j.error; } catch (_) {}
        throw new Error(errTxt);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
        let sep;
        while ((sep = buf.indexOf('\n\n')) !== -1) {
          handleSseBlock(buf.slice(0, sep));
          buf = buf.slice(sep + 2);
        }
      }
      if (buf.trim()) handleSseBlock(buf);
    } catch (err) {
      if (!err || err.name !== 'AbortError') {
        assistantMsg.error = 'Erreur : ' + (err ? err.message : 'connexion interrompue');
      }
    } finally {
      assistantMsg.isStreaming = false;
      assistantMsg.isThinking = false;
      assistantMsg.statusText = '';
      if (thinkStartAt > 0 && !thinkEnded) assistantMsg.thinkMs = Date.now() - thinkStartAt;
      setComposerBanner('');
      state.abortCtrl = null;
      setStreamingUI(false);
      chat.updatedAt = Date.now();
      persistAll();
      renderThread();
      renderSidebar();
      if (state.autoScroll) scrollToBottom(false);
      fetchModelsAndHealth();
      if (speakOnDone && assistantMsg.content && state.voiceOpen) {
        speakVoiceReply(assistantMsg.content);
      }
    }

    function handleSseBlock(block) {
      let evName = 'message';
      let dataStr = '';
      block.split('\n').forEach(function (l) {
        if (l.startsWith('event:')) evName = l.slice(6).trim();
        else if (l.startsWith('data:')) dataStr += (dataStr ? '\n' : '') + l.slice(5).trim();
      });
      if (!dataStr) return;
      let payload;
      try { payload = JSON.parse(dataStr); } catch (_) { return; }

      if (evName === 'status') {
        if (payload.phase === 'loading_model') {
          const target = getModelById(payload.model);
          const nm = target ? target.name : payload.model;
          assistantMsg.statusText = 'Chargement de ' + nm + '…';
          setComposerBanner('Changement vers ' + nm + '…');
          scheduleStreamingPatch();
        } else if (payload.phase === 'model_ready') {
          state.activeModelId = payload.model || state.activeModelId;
          state.gpuMb = Number(payload.gpu_mb || state.gpuMb);
          assistantMsg.modelId = state.activeModelId;
          if (payload.model_name) assistantMsg.modelName = payload.model_name;
          assistantMsg.statusText = 'Pré-remplissage…';
          setComposerBanner('');
          updateHardwareIndicators();
          updateModelLabels();
          scheduleStreamingPatch();
        }
      } else if (evName === 'meta') {
        implicitThink = !!(payload.implicit_think && payload.think);
        if (payload.model_id) { state.activeModelId = payload.model_id; assistantMsg.modelId = payload.model_id; }
        if (payload.model) assistantMsg.modelName = payload.model;
        if (typeof payload.gpu_mb === 'number') state.gpuMb = payload.gpu_mb;
        assistantMsg.statusText = 'Analyse…';
        updateModelLabels();
        scheduleStreamingPatch();
      } else if (evName === 'stats') {
        if (payload.phase === 'prefill') {
          assistantMsg.statusText = 'Génération… (' + Math.round(payload.tok_s || 0) + ' t/s prefill)';
          scheduleStreamingPatch();
        }
      } else if (evName === 'token') {
        rawAccum += (payload.text || '');
        const split = splitThinking(rawAccum, { implicitThink: implicitThink });
        if (split.think && thinkStartAt === 0) thinkStartAt = Date.now();
        if (!split.isThinking && thinkStartAt > 0 && !thinkEnded) {
          thinkEnded = true;
          assistantMsg.thinkMs = Date.now() - thinkStartAt;
        }
        assistantMsg.think = split.think;
        assistantMsg.content = split.answer;
        assistantMsg.isThinking = split.isThinking;
        assistantMsg.statusText = '';
        if (state.voiceOpen && split.answer) dom.voiceTranscript.textContent = split.answer;
        scheduleStreamingPatch();
      } else if (evName === 'error') {
        assistantMsg.error = payload.error || 'Erreur du moteur mali-llm';
        scheduleStreamingPatch();
      } else if (evName === 'done') {
        assistantMsg.stats = {
          prompt_tokens: payload.prompt_tokens || 0,
          kv_reused: payload.kv_reused || 0,
          gen_tokens: payload.gen_tokens || 0,
          prefill_tok_s: payload.prefill_tok_s || 0,
          decode_tok_s: payload.decode_tok_s || 0
        };
        if (typeof payload.gpu_mb === 'number') state.gpuMb = payload.gpu_mb;
      }
    }
  }

  /* ==================== Real Views: Projets, Code, Artéfacts ==================== */

  function renderProjectsView() {
    dom.projectsGrid.innerHTML = '';
    if (state.projects.length === 0) {
      dom.projectsGrid.innerHTML = '<div class="empty-state-box">Aucun projet créé.<br>Créez un projet pour associer un modèle local et des instructions système réutilisables à vos discussions.</div>';
      return;
    }

    state.projects.forEach(function (p) {
      const card = document.createElement('div');
      card.className = 'ws-card';

      const count = state.conversations.filter(function (c) { return c.projectId === p.id; }).length;
      const mObj = getModelById(p.modelId);

      card.innerHTML =
        '<div class="ws-card-top"><div class="ws-card-title">' + escHtml(p.name) + '</div></div>' +
        (p.description ? '<div class="ws-card-desc">' + escHtml(p.description) + '</div>' : '') +
        '<div class="ws-card-meta">' + escHtml((mObj ? mObj.name : (p.modelId || 'Modèle actif')) + ' · ' + count + ' discussion' + (count > 1 ? 's' : '')) + '</div>';

      const acts = document.createElement('div');
      acts.className = 'ws-card-actions';

      const openBtn = document.createElement('button');
      openBtn.type = 'button';
      openBtn.className = 'btn-primary btn-sm';
      openBtn.textContent = 'Nouvelle discussion';
      openBtn.addEventListener('click', function () {
        if (p.modelId && getModelById(p.modelId) && getModelById(p.modelId).available) {
          selectModel(p.modelId);
        }
        startNewChat(p.id);
      });

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'btn-secondary btn-sm';
      editBtn.textContent = 'Modifier';
      editBtn.addEventListener('click', function () { openProjectModal(p); });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn-danger btn-sm';
      delBtn.textContent = 'Supprimer';
      delBtn.addEventListener('click', function () {
        openDialog({
          title: 'Supprimer le projet ?',
          message: 'Le projet « ' + p.name + ' » sera supprimé (les discussions existantes sont conservées).',
          confirmLabel: 'Supprimer',
          danger: true,
          onConfirm: function () {
            state.projects = state.projects.filter(function (x) { return x.id !== p.id; });
            if (state.activeProjectId === p.id) { state.activeProjectId = null; updateActiveProjectBar(); }
            persistAll();
            renderProjectsView();
            showToast('Projet supprimé');
          }
        });
      });

      acts.appendChild(openBtn);
      acts.appendChild(editBtn);
      acts.appendChild(delBtn);
      card.appendChild(acts);
      dom.projectsGrid.appendChild(card);
    });
  }

  function openProjectModal(proj) {
    state.editingProjectId = proj ? proj.id : null;
    dom.projectModalTitle.textContent = proj ? 'Modifier le projet' : 'Nouveau projet';
    dom.projectNameInput.value = proj ? proj.name : '';
    dom.projectDescInput.value = proj ? (proj.description || '') : '';
    dom.projectSysInput.value = proj ? (proj.systemPrompt || '') : '';

    dom.projectModelSelect.innerHTML = '<option value="">Modèle actif</option>';
    state.models.filter(function (m) { return m.available; }).forEach(function (m) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.name;
      dom.projectModelSelect.appendChild(opt);
    });
    dom.projectModelSelect.value = (proj && proj.modelId) ? proj.modelId : '';
    dom.projectBackdrop.hidden = false;
    setTimeout(function () { dom.projectNameInput.focus(); }, 20);
  }

  function closeProjectModal() {
    dom.projectBackdrop.hidden = true;
    state.editingProjectId = null;
  }

  function saveProjectModal() {
    const name = dom.projectNameInput.value.trim();
    if (!name) { showToast('Donnez un nom au projet', true); return; }
    const desc = dom.projectDescInput.value.trim();
    const modelId = dom.projectModelSelect.value;
    const sys = dom.projectSysInput.value.trim();

    if (state.editingProjectId) {
      const p = getProjectById(state.editingProjectId);
      if (p) {
        p.name = name; p.description = desc; p.modelId = modelId; p.systemPrompt = sys; p.updatedAt = Date.now();
      }
    } else {
      state.projects.unshift({
        id: uid('p'), name: name, description: desc, modelId: modelId, systemPrompt: sys,
        createdAt: Date.now(), updatedAt: Date.now()
      });
    }
    persistAll();
    closeProjectModal();
    updateActiveProjectBar();
    renderProjectsView();
    showToast('Projet enregistré');
  }

  function renderCodeView() {
    const all = extractCodeBlocks(state.conversations);
    const langs = ['all'];
    all.forEach(function (b) { if (langs.indexOf(b.lang) === -1) langs.push(b.lang); });
    if (langs.indexOf(state.codeLangFilter) === -1) state.codeLangFilter = 'all';

    dom.codeLangPills.innerHTML = '';
    langs.forEach(function (l) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'filter-pill' + (l === state.codeLangFilter ? ' is-active' : '');
      btn.textContent = l === 'all' ? ('Tous (' + all.length + ')') : l;
      btn.addEventListener('click', function () { state.codeLangFilter = l; renderCodeView(); });
      dom.codeLangPills.appendChild(btn);
    });

    const q = state.codeSearchQuery.trim().toLowerCase();
    const filtered = all.filter(function (b) {
      if (state.codeLangFilter !== 'all' && b.lang !== state.codeLangFilter) return false;
      if (!q) return true;
      return b.lang.includes(q) || b.code.toLowerCase().includes(q) || b.chatTitle.toLowerCase().includes(q);
    });

    dom.codeSnippetsList.innerHTML = '';
    if (filtered.length === 0) {
      dom.codeSnippetsList.innerHTML = '<div class="empty-state-box">Aucun bloc de code trouvé.<br>Lancez une « Session Code » pour générer du C, Vulkan GLSL, Python ou JS avec vos modèles locaux.</div>';
      return;
    }

    filtered.forEach(function (item) {
      const wrap = document.createElement('div');
      const src = document.createElement('div');
      src.className = 'snippet-card-source';
      src.innerHTML = '<span>' + escHtml(item.chatTitle + ' · ' + item.modelName) + '</span>';

      const jump = document.createElement('button');
      jump.type = 'button';
      jump.className = 'action-btn';
      jump.textContent = 'Ouvrir';
      jump.addEventListener('click', function () { openChat(item.chatId); });
      src.appendChild(jump);
      wrap.appendChild(src);

      const block = document.createElement('div');
      block.className = 'code-block';
      const hdr = document.createElement('div');
      hdr.className = 'code-block-header';
      hdr.innerHTML = '<span class="code-lang">' + escHtml(item.lang) + '</span>';

      const rightBtns = document.createElement('div');
      rightBtns.style.display = 'flex';
      rightBtns.style.gap = '4px';

      const cpBtn = document.createElement('button');
      cpBtn.type = 'button';
      cpBtn.className = 'code-copy-btn';
      cpBtn.innerHTML = svgCopy() + '<span>Copier</span>';
      cpBtn.addEventListener('click', function () {
        copyToClipboard(item.code).then(function () { flashCopiedBtn(cpBtn, true); });
      });

      const dlBtn = document.createElement('button');
      dlBtn.type = 'button';
      dlBtn.className = 'code-copy-btn';
      dlBtn.textContent = 'Télécharger';
      dlBtn.addEventListener('click', function () {
        downloadFile('snippet.' + langToExt(item.lang), item.code, 'text/plain');
      });

      rightBtns.appendChild(cpBtn);
      rightBtns.appendChild(dlBtn);
      hdr.appendChild(rightBtns);
      block.appendChild(hdr);

      const pre = document.createElement('pre');
      pre.className = 'code-pre';
      pre.innerHTML = '<code>' + highlightCode(item.code, item.lang) + '</code>';
      block.appendChild(pre);
      wrap.appendChild(block);
      dom.codeSnippetsList.appendChild(wrap);
    });
  }

  function renderArtifactsView() {
    const items = extractArtifacts(state.conversations);
    dom.artifactsGrid.innerHTML = '';
    if (items.length === 0) {
      dom.artifactsGrid.innerHTML = '<div class="empty-state-box">Aucun artéfact généré pour l\'instant.<br>Les documents structurés, tableaux et extraits de code longs produits dans vos discussions apparaissent automatiquement ici.</div>';
      return;
    }

    const kindLabel = { code: 'Code', table: 'Tableau', doc: 'Document' };
    items.forEach(function (art) {
      const card = document.createElement('div');
      card.className = 'ws-card';
      card.innerHTML =
        '<div class="ws-card-top"><div class="ws-card-title">' + escHtml(art.title) + '</div></div>' +
        '<div class="ws-card-meta">' + escHtml((kindLabel[art.kind] || 'Artéfact') + ' · ' + art.chatTitle) + '</div>' +
        '<div class="ws-card-desc">' + escHtml(art.preview) + '</div>';

      const acts = document.createElement('div');
      acts.className = 'ws-card-actions';

      const prevBtn = document.createElement('button');
      prevBtn.type = 'button';
      prevBtn.className = 'btn-primary btn-sm';
      prevBtn.textContent = 'Afficher';
      prevBtn.addEventListener('click', function () { openArtifactPreview(art); });

      const jumpBtn = document.createElement('button');
      jumpBtn.type = 'button';
      jumpBtn.className = 'btn-secondary btn-sm';
      jumpBtn.textContent = 'Discussion';
      jumpBtn.addEventListener('click', function () { openChat(art.chatId); });

      acts.appendChild(prevBtn);
      acts.appendChild(jumpBtn);
      card.appendChild(acts);
      dom.artifactsGrid.appendChild(card);
    });
  }

  function openArtifactPreview(art) {
    state.activeArtifact = art;
    dom.artifactModalTitle.textContent = art.title;
    if (art.kind === 'code') {
      dom.artifactPreviewBody.innerHTML =
        '<div class="code-block"><div class="code-block-header"><span class="code-lang">' + escHtml(art.lang) + '</span></div>' +
        '<pre class="code-pre"><code>' + highlightCode(art.content, art.lang) + '</code></pre></div>';
    } else {
      dom.artifactPreviewBody.innerHTML = '<div class="prose">' + renderMarkdown(art.content, state.codeRegistry) + '</div>';
    }
    dom.artifactBackdrop.hidden = false;
  }

  function closeArtifactPreview() {
    dom.artifactBackdrop.hidden = true;
    state.activeArtifact = null;
  }

  /* ==================== Composer '+' Sheet & Model Picker ==================== */

  function openPlusMenu() {
    closeModelPicker();
    closeContextMenu();
    state.plusOpen = true;
    dom.plusThinkState.textContent = state.settings.think ? 'Activée' : 'Désactivée';
    dom.plusMenuBackdrop.hidden = false;
    dom.plusMenuSheet.hidden = false;
    dom.composerPlusBtn.setAttribute('aria-expanded', 'true');
  }

  function closePlusMenu() {
    if (!state.plusOpen) return;
    state.plusOpen = false;
    dom.plusMenuBackdrop.hidden = true;
    dom.plusMenuSheet.hidden = true;
    dom.composerPlusBtn.setAttribute('aria-expanded', 'false');
  }

  function openModelPicker(anchorEl) {
    closePlusMenu();
    closeContextMenu();
    state.pickerOpen = true;
    state.modelSearchQuery = '';
    dom.modelSearchInput.value = '';
    dom.modelPickerBackdrop.hidden = false;
    dom.modelPickerPopover.hidden = false;
    dom.modelPickerBtn.setAttribute('aria-expanded', 'true');

    fetchModelsAndHealth();
    renderModelPickerList();
    positionModelPicker(anchorEl || dom.modelPickerBtn);
    if (!isMobileViewport()) setTimeout(function () { dom.modelSearchInput.focus(); }, 20);
  }

  function closeModelPicker() {
    if (!state.pickerOpen) return;
    state.pickerOpen = false;
    dom.modelPickerBackdrop.hidden = true;
    dom.modelPickerPopover.hidden = true;
    dom.modelPickerBtn.setAttribute('aria-expanded', 'false');
  }

  function positionModelPicker(anchorEl) {
    if (window.innerWidth <= 640) {
      dom.modelPickerPopover.style.left = '';
      dom.modelPickerPopover.style.top = '';
      dom.modelPickerPopover.style.bottom = '';
      return;
    }
    const pop = dom.modelPickerPopover;
    const rect = anchorEl.getBoundingClientRect();
    const popW = Math.min(364, window.innerWidth - 24);
    const popH = Math.min(pop.scrollHeight || 390, Math.min(480, window.innerHeight * 0.72));
    let left = Math.max(12, Math.min(rect.left, window.innerWidth - popW - 12));
    const spaceAbove = rect.top - 12;
    const spaceBelow = window.innerHeight - rect.bottom - 12;

    pop.style.left = Math.round(left) + 'px';
    if (spaceAbove >= popH || spaceAbove > spaceBelow) {
      pop.style.top = 'auto';
      pop.style.bottom = Math.round(window.innerHeight - rect.top + 8) + 'px';
    } else {
      pop.style.bottom = 'auto';
      pop.style.top = Math.round(rect.bottom + 8) + 'px';
    }
  }

  function getFilteredModels() {
    const q = state.modelSearchQuery.trim().toLowerCase();
    return state.models.filter(function (m) {
      if (!q) return true;
      return (m.name || '').toLowerCase().includes(q) ||
             (m.quant || '').toLowerCase().includes(q) ||
             (m.arch || '').toLowerCase().includes(q) ||
             (m.description || '').toLowerCase().includes(q);
    });
  }

  function renderModelPickerList() {
    const items = getFilteredModels();
    const avail = items.filter(function (m) { return m.available; });
    const unavail = items.filter(function (m) { return !m.available; });
    const selectedId = currentSelectedModelId();

    if (state.pickerFocusIdx >= avail.length) state.pickerFocusIdx = Math.max(0, avail.length - 1);
    dom.modelPickerList.innerHTML = '';

    if (items.length === 0) {
      dom.modelPickerList.innerHTML = '<div class="sidebar-empty-hint">Aucun modèle ne correspond.</div>';
      return;
    }

    avail.forEach(function (m, idx) {
      dom.modelPickerList.appendChild(buildModelOption(m, m.id === selectedId, idx === state.pickerFocusIdx));
    });

    if (unavail.length > 0) {
      if (avail.length > 0) {
        const sep = document.createElement('div');
        sep.className = 'model-section-sep';
        dom.modelPickerList.appendChild(sep);
      }
      const hdr = document.createElement('div');
      hdr.className = 'model-section-title';
      hdr.textContent = 'Indisponible localement';
      dom.modelPickerList.appendChild(hdr);
      unavail.forEach(function (m) { dom.modelPickerList.appendChild(buildModelOption(m, false, false)); });
    }
  }

  function buildModelOption(m, isSelected, isFocused) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'option';
    btn.setAttribute('aria-selected', isSelected ? 'true' : 'false');
    btn.className = 'model-option' + (isSelected ? ' is-selected' : '') + (isFocused && m.available ? ' is-focused' : '') + (!m.available ? ' is-unavailable' : '');

    const main = document.createElement('div');
    main.className = 'model-opt-main';

    const top = document.createElement('div');
    top.className = 'model-opt-top';
    const loaded = (m.id === state.activeModelId && state.online);
    top.innerHTML = '<span class="model-opt-name">' + escHtml(m.name) + '</span>' + (loaded ? '<span class="model-loaded-dot" title="Chargé"></span>' : '');
    main.appendChild(top);

    if (m.description) {
      const desc = document.createElement('div');
      desc.className = 'model-opt-desc';
      desc.textContent = m.description;
      main.appendChild(desc);
    }

    const meta = document.createElement('div');
    meta.className = 'model-opt-meta';
    const shortBack = (m.backend || '').replace('Vulkan 1.3 · ', '').replace('Vulkan 1.3 + ', '');
    meta.textContent = [m.quant, shortBack, m.perf_hint ? m.perf_hint.split('·')[0].trim() : ''].filter(Boolean).join(' · ');
    main.appendChild(meta);

    if (!m.available && m.unavail_reason) {
      const un = document.createElement('div');
      un.className = 'model-opt-unavail';
      un.textContent = m.unavail_reason;
      main.appendChild(un);
    }

    const right = document.createElement('div');
    right.className = 'model-opt-right';
    const sz = document.createElement('span');
    sz.className = 'model-opt-size';
    sz.textContent = formatBytes(m.size_bytes);
    right.appendChild(sz);
    if (isSelected) {
      const chk = document.createElement('span');
      chk.className = 'model-opt-check';
      chk.innerHTML = svgCheck();
      right.appendChild(chk);
    }

    btn.appendChild(main);
    btn.appendChild(right);
    btn.addEventListener('click', function () {
      if (!m.available) { showToast(m.unavail_reason || 'Modèle non disponible', true); return; }
      selectModel(m.id);
    });
    return btn;
  }

  /* ==================== Context Menu, Dialogs & Settings ==================== */

  function openContextMenu(chatId, anchorEl) {
    closeModelPicker();
    closePlusMenu();
    state.ctxMenuChatId = chatId;
    const hasChat = !!chatId;
    dom.contextMenu.querySelectorAll('[data-action="rename"],[data-action="duplicate"],[data-action="export"]').forEach(function (el) {
      el.hidden = !hasChat;
    });
    dom.ctxDangerSep.hidden = !hasChat;
    dom.ctxDeleteItem.hidden = !hasChat;

    const menu = dom.contextMenu;
    menu.hidden = false;
    const r = anchorEl.getBoundingClientRect();
    const mw = 200, mh = hasChat ? 236 : 92;
    let left = r.right - mw;
    if (left < 10) left = Math.min(r.left, window.innerWidth - mw - 10);
    let top = r.bottom + 6;
    if (top + mh > window.innerHeight - 10) top = Math.max(10, r.top - mh - 6);
    menu.style.left = Math.round(left) + 'px';
    menu.style.top = Math.round(top) + 'px';
  }

  function closeContextMenu() {
    state.ctxMenuChatId = null;
    dom.contextMenu.hidden = true;
  }

  let dialogCallback = null;
  function openDialog(opts) {
    dom.dialogTitle.textContent = opts.title || '';
    dom.dialogMessage.textContent = opts.message || '';
    dom.dialogMessage.hidden = !opts.message;
    if (opts.inputValue !== undefined) {
      dom.dialogInput.value = opts.inputValue;
      dom.dialogInput.placeholder = opts.placeholder || '';
      dom.dialogInput.hidden = false;
    } else {
      dom.dialogInput.hidden = true;
    }
    dom.dialogConfirmBtn.textContent = opts.confirmLabel || 'Confirmer';
    dom.dialogConfirmBtn.className = opts.danger ? 'btn-danger' : 'btn-primary';
    dialogCallback = opts.onConfirm || null;
    dom.dialogBackdrop.hidden = false;
    if (!dom.dialogInput.hidden) setTimeout(function () { dom.dialogInput.focus(); dom.dialogInput.select(); }, 20);
  }

  function closeDialog() {
    dom.dialogBackdrop.hidden = true;
    dialogCallback = null;
  }

  function openRenameDialog(chat) {
    openDialog({
      title: 'Renommer la conversation',
      inputValue: chat.title || '',
      placeholder: 'Titre de la conversation',
      confirmLabel: 'Enregistrer',
      onConfirm: function (val) {
        const t = String(val || '').trim();
        if (!t) return;
        chat.title = t;
        chat.updatedAt = Date.now();
        persistAll();
        renderSidebar();
        updateTopbarTitle();
      }
    });
  }

  function confirmDeleteChat(chatId) {
    const chat = state.conversations.find(function (c) { return c.id === chatId; });
    if (!chat) return;
    openDialog({
      title: 'Supprimer la conversation ?',
      message: '« ' + (chat.title || 'Nouvelle discussion') + ' » sera définitivement supprimée.',
      confirmLabel: 'Supprimer',
      danger: true,
      onConfirm: function () {
        state.conversations = state.conversations.filter(function (c) { return c.id !== chatId; });
        persistAll();
        if (state.activeChatId === chatId) startNewChat();
        else renderSidebar();
        showToast('Conversation supprimée');
      }
    });
  }

  function openSettingsModal(tab) {
    closeModelPicker();
    closePlusMenu();
    closeContextMenu();
    syncSettingsUI();
    updateHardwareIndicators();
    dom.settingsBackdrop.hidden = false;
    if (tab) switchSettingsTab(tab);
  }

  function closeSettingsModal() { dom.settingsBackdrop.hidden = true; }

  function switchSettingsTab(tabName) {
    dom.settingsBackdrop.querySelectorAll('.modal-tab').forEach(function (t) {
      const act = t.dataset.tab === tabName;
      t.classList.toggle('is-active', act);
      t.setAttribute('aria-selected', act ? 'true' : 'false');
    });
    dom.settingsBackdrop.querySelectorAll('.tab-panel').forEach(function (p) {
      p.classList.toggle('is-active', p.dataset.panel === tabName);
    });
  }

  function syncSettingsUI() {
    dom.settingThemeSeg.querySelectorAll('.seg-btn').forEach(function (b) {
      b.classList.toggle('is-active', b.dataset.val === state.settings.theme);
    });
    dom.settingFontSeg.querySelectorAll('.seg-btn').forEach(function (b) {
      b.classList.toggle('is-active', b.dataset.val === state.settings.font);
    });
    dom.settingEnterSend.checked = !!state.settings.enterToSend;
    dom.settingShowStats.checked = !!state.settings.showStats;
    dom.settingSystemPrompt.value = state.settings.systemPrompt || '';

    dom.settingTemp.value = String(state.settings.temperature);
    dom.valTemp.textContent = Number(state.settings.temperature).toFixed(2);
    dom.settingTopP.value = String(state.settings.top_p);
    dom.valTopP.textContent = Number(state.settings.top_p).toFixed(2);
    dom.settingTopK.value = String(state.settings.top_k);
    dom.valTopK.textContent = String(state.settings.top_k);
    dom.settingRepeatPen.value = String(state.settings.repeat_penalty);
    dom.valRepeatPen.textContent = Number(state.settings.repeat_penalty).toFixed(2);
    dom.settingMaxTokens.value = String(state.settings.max_tokens);
    dom.valMaxTokens.textContent = String(state.settings.max_tokens);
    dom.settingPresencePen.value = String(state.settings.presence_penalty);
    dom.valPresencePen.textContent = Number(state.settings.presence_penalty).toFixed(2);
    dom.settingCtxSelect.value = String(state.settings.ctx || state.serverCtx || 4096);
  }

  /* ==================== Scroll, Drawer & Android Keyboard Physics ==================== */

  function scrollToBottom(smooth) {
    const el = dom.threadScroll;
    if (!el) return;
    if (smooth && el.scrollTo) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    else el.scrollTop = el.scrollHeight;
    dom.scrollBottomBtn.hidden = true;
  }

  function checkScrollPosition() {
    const el = dom.threadScroll;
    if (dom.app.classList.contains('is-empty')) {
      dom.scrollBottomBtn.hidden = true;
      return;
    }
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    state.autoScroll = (dist < 64);
    dom.scrollBottomBtn.hidden = (dist < 140);
  }

  function openMobileDrawer() {
    dom.app.classList.add('mobile-drawer-open');
    dom.sidebarScrim.hidden = false;
  }

  function closeMobileDrawer() {
    dom.app.classList.remove('mobile-drawer-open');
    dom.sidebarScrim.hidden = true;
  }

  function toggleSidebar() {
    if (isMobileViewport()) {
      if (dom.app.classList.contains('mobile-drawer-open')) closeMobileDrawer();
      else openMobileDrawer();
    } else {
      state.settings.sidebarCollapsed = !state.settings.sidebarCollapsed;
      saveSettings();
      dom.app.classList.toggle('sidebar-collapsed', state.settings.sidebarCollapsed);
    }
  }

  function autoResizeTextarea() {
    const ta = dom.promptInput;
    const prevH = ta.offsetHeight;
    ta.style.height = 'auto';
    const maxH = isMobileViewport() ? 124 : 160;
    const next = Math.min(maxH, Math.max(38, ta.scrollHeight));
    ta.style.height = next + 'px';
    if (next !== prevH && state.autoScroll && !dom.app.classList.contains('is-empty')) {
      scrollToBottom(false);
    }
  }

  function bindVisualViewport() {
    let baseH = window.innerHeight;
    const sync = function () {
      if (!isMobileViewport()) {
        dom.app.style.height = '';
        dom.app.classList.remove('keyboard-open');
        return;
      }
      const vv = window.visualViewport;
      const vh = vv ? Math.round(vv.height) : window.innerHeight;
      if (vh > baseH) baseH = vh;
      const kbdOpen = (baseH - vh > 120);
      dom.app.classList.toggle('keyboard-open', kbdOpen);
      if (vv && kbdOpen) {
        dom.app.style.height = vh + 'px';
        if (vv.offsetTop > 0) window.scrollTo(0, 0);
      } else {
        dom.app.style.height = '';
      }
      if (state.autoScroll && !dom.app.classList.contains('is-empty')) {
        requestAnimationFrame(function () { scrollToBottom(false); });
      }
    };

    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', sync);
      window.visualViewport.addEventListener('scroll', sync);
    }
    dom.promptInput.addEventListener('focus', function () {
      if (isMobileViewport()) {
        setTimeout(sync, 120);
        if (state.autoScroll && !dom.app.classList.contains('is-empty')) {
          setTimeout(function () { scrollToBottom(false); }, 240);
        }
      }
    });
    dom.promptInput.addEventListener('blur', function () {
      if (isMobileViewport()) setTimeout(sync, 140);
    });
    window.addEventListener('orientationchange', function () {
      setTimeout(function () { baseH = window.innerHeight; sync(); }, 250);
    });
    window.addEventListener('resize', function () {
      if (!isMobileViewport()) {
        closeMobileDrawer();
        dom.app.style.height = '';
        dom.app.classList.remove('keyboard-open');
        dom.app.classList.toggle('sidebar-collapsed', !!state.settings.sidebarCollapsed);
      } else {
        sync();
      }
    });
  }

  /* ==================== Event Bindings ==================== */

  function bindEvents() {
    dom.sidebarCollapseBtn.addEventListener('click', toggleSidebar);
    dom.sidebarOpenBtn.addEventListener('click', toggleSidebar);
    dom.sidebarScrim.addEventListener('click', closeMobileDrawer);
    dom.brandNewBtn.addEventListener('click', function () { startNewChat(null); });
    dom.newChatBtn.addEventListener('click', function () { startNewChat(null); });
    dom.topbarNewBtn.addEventListener('click', function () { startNewChat(null); });
    dom.topbarMenuBtn.addEventListener('click', function () { openContextMenu(state.activeChatId, dom.topbarMenuBtn); });
    dom.chatTitleBtn.addEventListener('click', function () {
      if (state.view === 'chat' && state.activeChatId) {
        openContextMenu(state.activeChatId, dom.chatTitleBtn);
      } else if (state.view === 'chat') {
        openModelPicker(dom.modelPickerBtn);
      }
    });

    if (dom.railSearchBtn) {
      dom.railSearchBtn.addEventListener('click', function () {
        state.settings.sidebarCollapsed = false;
        saveSettings();
        dom.app.classList.remove('sidebar-collapsed');
        setTimeout(function () { dom.chatSearchInput.focus(); }, 60);
      });
    }

    // Swipe-left to close drawer on touch devices
    let touchStartX = 0;
    dom.sidebar.addEventListener('touchstart', function (ev) {
      if (ev.touches.length === 1) touchStartX = ev.touches[0].clientX;
    }, { passive: true });
    dom.sidebar.addEventListener('touchend', function (ev) {
      if (ev.changedTouches.length === 1 && isMobileViewport() && touchStartX - ev.changedTouches[0].clientX > 56) {
        closeMobileDrawer();
      }
    }, { passive: true });

    // Bottom Navigation Bar
    dom.bottomNav.addEventListener('click', function (ev) {
      const btn = ev.target.closest('.bnav-item');
      if (!btn) return;
      switchView(btn.getAttribute('data-nav'));
    });

    // Sidebar controls
    dom.chatSearchInput.addEventListener('input', function () { state.searchQuery = dom.chatSearchInput.value; renderSidebar(); });
    dom.chatSearchClear.addEventListener('click', function () { state.searchQuery = ''; dom.chatSearchInput.value = ''; renderSidebar(); dom.chatSearchInput.focus(); });
    dom.sidebarModelsBtn.addEventListener('click', function () { closeMobileDrawer(); openModelPicker(dom.modelPickerBtn); });
    dom.hwStatusBtn.addEventListener('click', function () { closeMobileDrawer(); openSettingsModal('engine'); });
    dom.sidebarSettingsBtn.addEventListener('click', function () { closeMobileDrawer(); openSettingsModal('appearance'); });
    dom.themeToggleBtn.addEventListener('click', function () {
      state.settings.theme = (resolveTheme(state.settings.theme) === 'dark') ? 'light' : 'dark';
      saveSettings();
      applySettings();
    });

    // Active project chip clear
    dom.clearActiveProjectBtn.addEventListener('click', function () {
      state.activeProjectId = null;
      const chat = getActiveChat();
      if (chat) { chat.projectId = null; persistAll(); }
      updateActiveProjectBar();
    });

    // Composer
    dom.promptInput.addEventListener('input', function () { autoResizeTextarea(); updateComposerRightButtons(); });
    dom.promptInput.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing && state.settings.enterToSend) {
        ev.preventDefault();
        if (!state.streaming && (dom.promptInput.value.trim() || state.attachments.length > 0)) sendUserPrompt();
      }
    });
    dom.sendBtn.addEventListener('click', function () {
      if (state.streaming) stopGeneration();
      else sendUserPrompt();
    });
    dom.composerPlusBtn.addEventListener('click', function () {
      if (state.plusOpen) closePlusMenu();
      else openPlusMenu();
    });
    dom.thinkToggleBtn.addEventListener('click', function () {
      state.settings.think = !state.settings.think;
      saveSettings();
      applySettings();
      showToast(state.settings.think ? 'Réflexion étendue activée' : 'Réflexion étendue désactivée');
    });
    dom.modelPickerBtn.addEventListener('click', function () {
      if (state.pickerOpen) closeModelPicker();
      else openModelPicker(dom.modelPickerBtn);
    });
    dom.micBtn.addEventListener('click', toggleDictation);
    dom.voiceModeBtn.addEventListener('click', openVoiceMode);
    dom.fileAttachInput.addEventListener('change', function () { handleAttachFiles(dom.fileAttachInput.files); });

    // Composer '+' sheet actions
    dom.plusMenuBackdrop.addEventListener('click', closePlusMenu);
    dom.plusMenuSheet.addEventListener('click', function (ev) {
      const item = ev.target.closest('.sheet-item');
      if (!item) return;
      const act = item.getAttribute('data-plus');
      closePlusMenu();
      if (act === 'attach') dom.fileAttachInput.click();
      else if (act === 'think') {
        state.settings.think = !state.settings.think;
        saveSettings();
        applySettings();
      } else if (act === 'models') openModelPicker(dom.modelPickerBtn);
      else if (act === 'settings') openSettingsModal('generation');
    });

    // Starter chips
    dom.starterChips.addEventListener('click', function (ev) {
      const chip = ev.target.closest('.starter-chip');
      if (!chip) return;
      dom.promptInput.value = chip.getAttribute('data-prompt') || '';
      autoResizeTextarea();
      updateComposerRightButtons();
      dom.promptInput.focus();
    });

    // Thread scroll & code block copy delegation
    dom.threadScroll.addEventListener('scroll', checkScrollPosition, { passive: true });
    dom.scrollBottomBtn.addEventListener('click', function () { state.autoScroll = true; scrollToBottom(true); });
    dom.messagesList.addEventListener('click', function (ev) {
      const btn = ev.target.closest('.code-copy-btn');
      if (!btn) return;
      const code = state.codeRegistry.get(btn.getAttribute('data-copy-code')) || '';
      copyToClipboard(code).then(function () { flashCopiedBtn(btn, true); });
    });

    // Model Picker events
    dom.modelPickerBackdrop.addEventListener('click', closeModelPicker);
    dom.modelSearchInput.addEventListener('input', function () {
      state.modelSearchQuery = dom.modelSearchInput.value;
      state.pickerFocusIdx = 0;
      renderModelPickerList();
    });
    dom.modelSearchInput.addEventListener('keydown', function (ev) {
      const avail = getFilteredModels().filter(function (m) { return m.available; });
      if (ev.key === 'ArrowDown' && avail.length > 0) {
        ev.preventDefault();
        state.pickerFocusIdx = (state.pickerFocusIdx + 1) % avail.length;
        renderModelPickerList();
        const f = dom.modelPickerList.querySelector('.model-option.is-focused');
        if (f && f.scrollIntoView) f.scrollIntoView({ block: 'nearest' });
      } else if (ev.key === 'ArrowUp' && avail.length > 0) {
        ev.preventDefault();
        state.pickerFocusIdx = (state.pickerFocusIdx - 1 + avail.length) % avail.length;
        renderModelPickerList();
        const f = dom.modelPickerList.querySelector('.model-option.is-focused');
        if (f && f.scrollIntoView) f.scrollIntoView({ block: 'nearest' });
      } else if (ev.key === 'Enter' && avail[state.pickerFocusIdx]) {
        ev.preventDefault();
        selectModel(avail[state.pickerFocusIdx].id);
      } else if (ev.key === 'Escape') {
        ev.preventDefault();
        closeModelPicker();
      }
    });
    dom.pickerBackendSeg.addEventListener('click', function (ev) {
      const btn = ev.target.closest('.seg-btn');
      if (!btn || btn.disabled) return;
      const mid = currentSelectedModelId();
      if (mid) selectModel(mid, btn.getAttribute('data-backend'));
    });
    dom.pickerCtxSelect.addEventListener('change', function () {
      const nextCtx = Number(dom.pickerCtxSelect.value);
      state.settings.ctx = nextCtx;
      saveSettings();
      syncSettingsUI();
      const mid = currentSelectedModelId();
      if (mid && !state.streaming) selectModel(mid, currentSelectedBackend(), nextCtx);
    });

    // Context menu
    dom.contextMenu.addEventListener('click', function (ev) {
      const item = ev.target.closest('.ctx-item');
      if (!item) return;
      const action = item.getAttribute('data-action');
      const cid = state.ctxMenuChatId;
      closeContextMenu();
      if (action === 'models') openModelPicker(dom.modelPickerBtn);
      else if (action === 'settings') openSettingsModal('generation');
      else if (cid && action === 'rename') startInlineRename(cid);
      else if (cid && action === 'duplicate') duplicateChat(cid);
      else if (cid && action === 'export') exportChatMarkdown(cid);
      else if (cid && action === 'delete') confirmDeleteChat(cid);
    });
    document.addEventListener('click', function (ev) {
      if (!dom.contextMenu.hidden &&
          !dom.contextMenu.contains(ev.target) &&
          !ev.target.closest('.chat-item-more') &&
          !ev.target.closest('#topbarMenuBtn') &&
          !ev.target.closest('#chatTitleBtn')) {
        closeContextMenu();
      }
    });

    // Voice Mode Overlay controls
    dom.voiceCloseBtn.addEventListener('click', closeVoiceMode);
    dom.voiceToggleListenBtn.addEventListener('click', startVoiceListening);
    dom.voiceStopSpeakBtn.addEventListener('click', function () {
      stopGeneration();
      stopSpeech();
      updateVoiceOverlayUI();
    });

    // Projects, Code & Artifacts views
    dom.newProjectBtn.addEventListener('click', function () { openProjectModal(null); });
    dom.projectCloseBtn.addEventListener('click', closeProjectModal);
    dom.projectCancelBtn.addEventListener('click', closeProjectModal);
    dom.projectBackdrop.addEventListener('click', function (ev) { if (ev.target === dom.projectBackdrop) closeProjectModal(); });
    dom.projectSaveBtn.addEventListener('click', saveProjectModal);

    dom.newCodeChatBtn.addEventListener('click', function () {
      startNewChat(null, 'Décrivez la fonction, le bug ou le shader à écrire…');
    });
    dom.codeSearchInput.addEventListener('input', function () {
      state.codeSearchQuery = dom.codeSearchInput.value;
      renderCodeView();
    });

    dom.artifactCloseBtn.addEventListener('click', closeArtifactPreview);
    dom.artifactBackdrop.addEventListener('click', function (ev) { if (ev.target === dom.artifactBackdrop) closeArtifactPreview(); });
    dom.artifactCopyBtn.addEventListener('click', function () {
      if (!state.activeArtifact) return;
      copyToClipboard(state.activeArtifact.content).then(function () { showToast('Artéfact copié'); });
    });
    dom.artifactDownloadBtn.addEventListener('click', function () {
      if (!state.activeArtifact) return;
      const ext = state.activeArtifact.kind === 'code' ? langToExt(state.activeArtifact.lang) : 'md';
      downloadFile('artefact.' + ext, state.activeArtifact.content, 'text/plain');
    });

    // Settings Modal
    dom.settingsCloseBtn.addEventListener('click', closeSettingsModal);
    dom.settingsBackdrop.addEventListener('click', function (ev) { if (ev.target === dom.settingsBackdrop) closeSettingsModal(); });
    dom.settingsBackdrop.querySelectorAll('.modal-tab').forEach(function (tab) {
      tab.addEventListener('click', function () { switchSettingsTab(tab.dataset.tab); });
    });
    dom.settingThemeSeg.addEventListener('click', function (ev) {
      const b = ev.target.closest('.seg-btn');
      if (!b) return;
      state.settings.theme = b.dataset.val;
      saveSettings();
      applySettings();
    });
    dom.settingFontSeg.addEventListener('click', function (ev) {
      const b = ev.target.closest('.seg-btn');
      if (!b) return;
      state.settings.font = b.dataset.val;
      saveSettings();
      applySettings();
    });
    dom.settingEnterSend.addEventListener('change', function () { state.settings.enterToSend = dom.settingEnterSend.checked; saveSettings(); });
    dom.settingShowStats.addEventListener('change', function () { state.settings.showStats = dom.settingShowStats.checked; saveSettings(); renderThread(); });
    dom.settingSystemPrompt.addEventListener('input', function () { state.settings.systemPrompt = dom.settingSystemPrompt.value; saveSettings(); });

    function bindSlider(inputEl, valEl, key, decimals) {
      inputEl.addEventListener('input', function () {
        const v = Number(inputEl.value);
        state.settings[key] = v;
        valEl.textContent = decimals > 0 ? v.toFixed(decimals) : String(Math.round(v));
        saveSettings();
      });
    }
    bindSlider(dom.settingTemp, dom.valTemp, 'temperature', 2);
    bindSlider(dom.settingTopP, dom.valTopP, 'top_p', 2);
    bindSlider(dom.settingTopK, dom.valTopK, 'top_k', 0);
    bindSlider(dom.settingRepeatPen, dom.valRepeatPen, 'repeat_penalty', 2);
    bindSlider(dom.settingMaxTokens, dom.valMaxTokens, 'max_tokens', 0);
    bindSlider(dom.settingPresencePen, dom.valPresencePen, 'presence_penalty', 2);

    dom.resetSamplingBtn.addEventListener('click', function () {
      state.settings.temperature = DEFAULT_SETTINGS.temperature;
      state.settings.top_p = DEFAULT_SETTINGS.top_p;
      state.settings.top_k = DEFAULT_SETTINGS.top_k;
      state.settings.repeat_penalty = DEFAULT_SETTINGS.repeat_penalty;
      state.settings.presence_penalty = DEFAULT_SETTINGS.presence_penalty;
      state.settings.max_tokens = DEFAULT_SETTINGS.max_tokens;
      saveSettings();
      syncSettingsUI();
      showToast('Paramètres de génération réinitialisés');
    });
    dom.settingCtxSelect.addEventListener('change', function () {
      const nextCtx = Number(dom.settingCtxSelect.value);
      state.settings.ctx = nextCtx;
      saveSettings();
      const mid = currentSelectedModelId();
      if (mid && !state.streaming) selectModel(mid, currentSelectedBackend(), nextCtx);
    });
    dom.resetKvBtn.addEventListener('click', function () {
      fetch('/api/reset', { method: 'POST' })
        .then(function () { showToast('KV Cache réinitialisé'); })
        .catch(function () { showToast('Erreur lors du reset KV', true); });
    });
    dom.exportAllBtn.addEventListener('click', function () {
      downloadFile('mali-llm-backup.json', JSON.stringify({
        exportedAt: new Date().toISOString(),
        conversations: state.conversations,
        projects: state.projects
      }, null, 2), 'application/json');
      showToast('Sauvegarde JSON téléchargée');
    });
    dom.clearAllChatsBtn.addEventListener('click', function () {
      closeSettingsModal();
      openDialog({
        title: 'Effacer tout l\'historique ?',
        message: 'Toutes vos conversations locales (' + state.conversations.length + ') seront définitivement supprimées.',
        confirmLabel: 'Tout supprimer',
        danger: true,
        onConfirm: function () {
          state.conversations = [];
          persistAll();
          startNewChat(null);
          showToast('Historique vidé');
        }
      });
    });

    // Generic dialog
    dom.dialogCloseBtn.addEventListener('click', closeDialog);
    dom.dialogCancelBtn.addEventListener('click', closeDialog);
    dom.dialogBackdrop.addEventListener('click', function (ev) { if (ev.target === dom.dialogBackdrop) closeDialog(); });
    dom.dialogConfirmBtn.addEventListener('click', function () {
      const cb = dialogCallback;
      const val = dom.dialogInput.value;
      closeDialog();
      if (cb) cb(val);
    });
    dom.dialogInput.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter') { ev.preventDefault(); dom.dialogConfirmBtn.click(); }
    });

    // Global shortcuts
    document.addEventListener('keydown', function (ev) {
      const mod = ev.ctrlKey || ev.metaKey;
      if (ev.key === 'Escape') {
        if (state.voiceOpen) closeVoiceMode();
        else if (!dom.dialogBackdrop.hidden) closeDialog();
        else if (!dom.projectBackdrop.hidden) closeProjectModal();
        else if (!dom.artifactBackdrop.hidden) closeArtifactPreview();
        else if (!dom.settingsBackdrop.hidden) closeSettingsModal();
        else if (state.plusOpen) closePlusMenu();
        else if (state.pickerOpen) closeModelPicker();
        else if (!dom.contextMenu.hidden) closeContextMenu();
        else if (dom.app.classList.contains('mobile-drawer-open')) closeMobileDrawer();
      } else if (mod && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        startNewChat(null);
      } else if (mod && ev.key.toLowerCase() === 'b') {
        ev.preventDefault();
        toggleSidebar();
      } else if (mod && ev.key.toLowerCase() === 'm') {
        ev.preventDefault();
        if (state.pickerOpen) closeModelPicker();
        else openModelPicker(dom.modelPickerBtn);
      }
    });

    if (window.matchMedia) {
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function () {
        if (state.settings.theme === 'system') applySettings();
      });
    }
  }

  /* ==================== Bootstrap ==================== */

  function init() {
    loadLocalSettings();
    loadLocalData();
    applySettings();
    bindEvents();
    bindVisualViewport();
    renderSidebar();
    updateComposerRightButtons();
    updateTopbarTitle();

    fetchModelsAndHealth();
    syncServerData();

    setInterval(function () {
      if (!document.hidden && !state.switchingModel) fetchModelsAndHealth();
    }, 15000);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof window !== 'undefined' ? window : globalThis);
