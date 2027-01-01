package com.malillm.core.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay

private sealed interface MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock
    data class Paragraph(val text: String) : MdBlock
    data class Bullet(val marker: String, val text: String) : MdBlock
    data class Quote(val text: String) : MdBlock
    data class Code(val lang: String, val code: String) : MdBlock
    data class Table(val headers: List<String>, val rows: List<List<String>>) : MdBlock
}

private fun parseMarkdownBlocks(markdown: String): List<MdBlock> {
    val lines = markdown.replace("\r\n", "\n").split("\n")
    val blocks = mutableListOf<MdBlock>()
    var i = 0
    while (i < lines.size) {
        val line = lines[i]
        val trimmed = line.trim()
        if (trimmed.isEmpty()) {
            i++
            continue
        }
        // Fenced code block (also gracefully renders unclosed block while streaming!)
        if (trimmed.startsWith("```")) {
            val lang = trimmed.removePrefix("```").trim()
            val sb = StringBuilder()
            i++
            while (i < lines.size && !lines[i].trim().startsWith("```")) {
                if (sb.isNotEmpty()) sb.append('\n')
                sb.append(lines[i])
                i++
            }
            if (i < lines.size && lines[i].trim().startsWith("```")) i++
            blocks += MdBlock.Code(lang.ifBlank { "code" }, sb.toString())
            continue
        }
        // Headings
        val hMatch = Regex("^(#{1,3})\\s+(.+)$").find(trimmed)
        if (hMatch != null) {
            blocks += MdBlock.Heading(hMatch.groupValues[1].length, hMatch.groupValues[2])
            i++
            continue
        }
        // Markdown Table
        if (trimmed.startsWith("|") && i + 1 < lines.size &&
            Regex("^\\|[\\s:|-]+\\|$").matches(lines[i + 1].trim())
        ) {
            val headers = trimmed.trim('|').split("|").map { it.trim() }
            i += 2
            val rows = mutableListOf<List<String>>()
            while (i < lines.size && lines[i].trim().startsWith("|")) {
                rows += lines[i].trim().trim('|').split("|").map { it.trim() }
                i++
            }
            blocks += MdBlock.Table(headers, rows)
            continue
        }
        // Blockquote
        if (trimmed.startsWith(">")) {
            val qLines = mutableListOf<String>()
            while (i < lines.size && lines[i].trim().startsWith(">")) {
                qLines += lines[i].trim().removePrefix(">").trim()
                i++
            }
            blocks += MdBlock.Quote(qLines.joinToString("\n"))
            continue
        }
        // Bullet or numbered list
        val ulMatch = Regex("^[-*+]\\s+(.+)$").find(trimmed)
        if (ulMatch != null) {
            blocks += MdBlock.Bullet("•", ulMatch.groupValues[1])
            i++
            continue
        }
        val olMatch = Regex("^(\\d+\\.)\\s+(.+)$").find(trimmed)
        if (olMatch != null) {
            blocks += MdBlock.Bullet(olMatch.groupValues[1], olMatch.groupValues[2])
            i++
            continue
        }
        // Paragraph
        val pLines = mutableListOf(line)
        i++
        while (i < lines.size) {
            val next = lines[i].trim()
            if (next.isEmpty() || next.startsWith("```") || next.startsWith("#") ||
                next.startsWith(">") || next.startsWith("|") ||
                Regex("^[-*+]\\s+").containsMatchIn(next) ||
                Regex("^\\d+\\.\\s+").containsMatchIn(next)
            ) break
            pLines += lines[i]
            i++
        }
        blocks += MdBlock.Paragraph(pLines.joinToString("\n"))
    }
    return blocks
}

private fun formatInlineMarkdown(text: String, palette: MaliPalette): AnnotatedString =
    buildAnnotatedString {
        var idx = 0
        while (idx < text.length) {
            when {
                text.startsWith("**", idx) -> {
                    val end = text.indexOf("**", idx + 2)
                    if (end > idx + 2) {
                        withStyle(SpanStyle(fontWeight = FontWeight.SemiBold, color = palette.textPrimary)) {
                            append(text.substring(idx + 2, end))
                        }
                        idx = end + 2
                    } else {
                        append("**"); idx += 2
                    }
                }
                text[idx] == '`' -> {
                    val end = text.indexOf('`', idx + 1)
                    if (end > idx + 1) {
                        withStyle(
                            SpanStyle(
                                fontFamily = FontFamily.Monospace,
                                background = palette.elevated,
                                color = palette.accent,
                                fontSize = 13.5.sp
                            )
                        ) {
                            append(" ${text.substring(idx + 1, end)} ")
                        }
                        idx = end + 1
                    } else {
                        append('`'); idx++
                    }
                }
                text[idx] == '*' && (idx == 0 || text[idx - 1] != '*') -> {
                    val end = text.indexOf('*', idx + 1)
                    if (end > idx + 1 && !text.startsWith("**", idx)) {
                        withStyle(SpanStyle(fontStyle = FontStyle.Italic)) {
                            append(text.substring(idx + 1, end))
                        }
                        idx = end + 1
                    } else {
                        append('*'); idx++
                    }
                }
                else -> {
                    append(text[idx])
                    idx++
                }
            }
        }
    }

private val CODE_KEYWORDS = setOf(
    "fun", "val", "var", "class", "object", "interface", "return", "if", "else", "when", "for", "while",
    "import", "package", "private", "public", "override", "suspend", "data", "sealed", "enum",
    "int", "float", "double", "void", "char", "uint32_t", "uint64_t", "size_t", "const", "static", "struct",
    "def", "async", "await", "from", "True", "False", "None", "function", "let", "export", "layout", "uniform"
)

fun highlightCode(code: String, language: String, isDark: Boolean): AnnotatedString = buildAnnotatedString {
    val kwColor = if (isDark) Color(0xFFCF8EF4) else Color(0xFF7C3AED)
    val strColor = if (isDark) Color(0xFF86EFAC) else Color(0xFF15803D)
    val cmtColor = if (isDark) Color(0xFF7A7A72) else Color(0xFF6B7280)
    val numColor = if (isDark) Color(0xFFFDBA74) else Color(0xFFC2410C)
    val addColor = if (isDark) Color(0xFF4ADE80) else Color(0xFF15803D)
    val delColor = if (isDark) Color(0xFFF87171) else Color(0xFFDC2626)

    val isDiff = language.equals("diff", true) || language.equals("patch", true)
    val lines = code.split("\n")
    lines.forEachIndexed { lineIdx, line ->
        if (lineIdx > 0) append('\n')
        if (isDiff) {
            val c = when {
                line.startsWith("+") -> addColor
                line.startsWith("-") -> delColor
                line.startsWith("@@") -> kwColor
                else -> Color.Unspecified
            }
            if (c != Color.Unspecified) withStyle(SpanStyle(color = c)) { append(line) } else append(line)
            return@forEachIndexed
        }
        val trim = line.trimStart()
        if (trim.startsWith("//") || trim.startsWith("#") || trim.startsWith("/*")) {
            withStyle(SpanStyle(color = cmtColor)) { append(line) }
            return@forEachIndexed
        }
        var i = 0
        while (i < line.length) {
            val ch = line[i]
            when {
                ch == '"' || ch == '\'' -> {
                    val quote = ch
                    var j = i + 1
                    while (j < line.length && line[j] != quote) {
                        if (line[j] == '\\' && j + 1 < line.length) j += 2 else j++
                    }
                    if (j < line.length) j++
                    withStyle(SpanStyle(color = strColor)) { append(line.substring(i, j)) }
                    i = j
                }
                ch.isDigit() -> {
                    var j = i
                    while (j < line.length && (line[j].isLetterOrDigit() || line[j] == '.')) j++
                    withStyle(SpanStyle(color = numColor)) { append(line.substring(i, j)) }
                    i = j
                }
                ch.isLetter() || ch == '_' -> {
                    var j = i
                    while (j < line.length && (line[j].isLetterOrDigit() || line[j] == '_')) j++
                    val word = line.substring(i, j)
                    if (word in CODE_KEYWORDS) {
                        withStyle(SpanStyle(color = kwColor, fontWeight = FontWeight.Medium)) { append(word) }
                    } else {
                        append(word)
                    }
                    i = j
                }
                else -> {
                    append(ch)
                    i++
                }
            }
        }
    }
}

@Composable
fun MarkdownText(
    markdown: String,
    modifier: Modifier = Modifier
) {
    val palette = LocalMaliPalette.current
    val blocks = remember(markdown) { parseMarkdownBlocks(markdown) }

    SelectionContainer(modifier = modifier) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            blocks.forEach { block ->
                when (block) {
                    is MdBlock.Heading -> {
                        val size = when (block.level) {
                            1 -> 19.sp
                            2 -> 17.sp
                            else -> 15.5.sp
                        }
                        Text(
                            text = formatInlineMarkdown(block.text, palette),
                            color = palette.textPrimary,
                            fontSize = size,
                            fontWeight = FontWeight.SemiBold,
                            lineHeight = (size.value + 6f).sp,
                            modifier = Modifier.padding(top = 4.dp)
                        )
                    }
                    is MdBlock.Paragraph -> {
                        Text(
                            text = formatInlineMarkdown(block.text, palette),
                            style = MaterialTheme.typography.bodyLarge,
                            color = palette.textPrimary
                        )
                    }
                    is MdBlock.Bullet -> {
                        Row(modifier = Modifier.fillMaxWidth()) {
                            Text(
                                text = block.marker,
                                color = palette.textSecondary,
                                style = MaterialTheme.typography.bodyLarge,
                                modifier = Modifier.width(22.dp)
                            )
                            Text(
                                text = formatInlineMarkdown(block.text, palette),
                                style = MaterialTheme.typography.bodyLarge,
                                color = palette.textPrimary,
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                    is MdBlock.Quote -> {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(6.dp))
                                .background(palette.elevated.copy(alpha = 0.6f))
                                .padding(10.dp)
                        ) {
                            Box(
                                modifier = Modifier
                                    .width(3.dp)
                                    .height(20.dp)
                                    .background(palette.accent, RoundedCornerShape(2.dp))
                            )
                            Spacer(Modifier.width(10.dp))
                            Text(
                                text = formatInlineMarkdown(block.text, palette),
                                style = MaterialTheme.typography.bodyMedium,
                                color = palette.textSecondary
                            )
                        }
                    }
                    is MdBlock.Code -> {
                        CodeBlockCard(language = block.lang, code = block.code)
                    }
                    is MdBlock.Table -> {
                        MarkdownTable(headers = block.headers, rows = block.rows)
                    }
                }
            }
        }
    }
}

@Composable
fun CodeBlockCard(
    language: String,
    code: String,
    modifier: Modifier = Modifier
) {
    val palette = LocalMaliPalette.current
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1500)
            copied = false
        }
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .border(1.dp, palette.border, RoundedCornerShape(12.dp))
            .background(palette.codeBackground)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(palette.codeHeader)
                .padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = language.lowercase(),
                color = palette.textSecondary,
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp
            )
            IconButton(
                onClick = {
                    clipboard.setText(AnnotatedString(code))
                    copied = true
                },
                modifier = Modifier.size(28.dp)
            ) {
                Icon(
                    imageVector = if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy,
                    contentDescription = "Copier le code",
                    tint = if (copied) palette.success else palette.textSecondary,
                    modifier = Modifier.size(16.dp)
                )
            }
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(12.dp)
        ) {
            Text(
                text = remember(code, language, palette.isDark) {
                    highlightCode(code, language, palette.isDark)
                },
                fontFamily = FontFamily.Monospace,
                fontSize = 13.sp,
                lineHeight = 19.sp,
                color = palette.textPrimary
            )
        }
    }
}

@Composable
private fun MarkdownTable(headers: List<String>, rows: List<List<String>>) {
    val palette = LocalMaliPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .clip(RoundedCornerShape(10.dp))
            .border(1.dp, palette.border, RoundedCornerShape(10.dp))
            .background(palette.codeBackground)
    ) {
        Row(modifier = Modifier.background(palette.codeHeader)) {
            headers.forEach { h ->
                Text(
                    text = h,
                    color = palette.textPrimary,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp,
                    modifier = Modifier
                        .width(120.dp)
                        .padding(horizontal = 10.dp, vertical = 8.dp)
                )
            }
        }
        rows.forEach { row ->
            Row(modifier = Modifier.border(0.5.dp, palette.border)) {
                headers.indices.forEach { col ->
                    Text(
                        text = row.getOrNull(col) ?: "",
                        color = palette.textSecondary,
                        fontSize = 13.sp,
                        modifier = Modifier
                            .width(120.dp)
                            .padding(horizontal = 10.dp, vertical = 7.dp)
                    )
                }
            }
        }
    }
}
