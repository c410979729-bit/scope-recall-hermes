"""Conservative automatic-recall eligibility, shared by every host.

Only whole conversational messages are skipped. A self-contained topic following
a conversational preamble is searched in its own words.
"""

from __future__ import annotations

import ast
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterator
from itertools import groupby
from typing import Protocol

from ..contracts import ContractError, TrustedContext
from .capture_filters import strip_attachment_placeholders, without_private
from .recall_gatekeeper import RECALL_QUERY_CHARS
from .recall_policy import asks_without_answering, code_identifiers, hard_identifiers
from .source_qualification import iter_pasted_tags

_SOCIAL = re.compile(
    r"(?:ok(?:ay)?|yes|yeah|yep|sure|alright|understood|got it|sounds good|"
    r"thanks?(?: you)?|thank you|well done|great(?: job)?|good (?:job|work)|excellent|perfect|approved|"
    r"good (?:morning|afternoon|evening)|hi|hello|早上好|早安|下午好|晚上好|你好(?:呀|啊)?|"
    r"好的?|行|可以|同意|没问题|嗯+|收到|明白了?|知道了|谢谢(?:你)?|辛苦了|太棒了|你?真棒|干得好|做得(?:很)?好|不错)",
    re.I,
)
_FOLLOW_THROUGH = re.compile(
    r"(?:please\s+)?(?:continue|resume|go on|go ahead|keep going|carry on|proceed|"
    r"(?:let['’]s )?do (?:that|it)|(?:do|proceed with) (?:what|as) you (?:recommend|suggest)(?:ed)?)"
    r"(?:\s+please)?|(?:请)?(?:继续|接着|继续执行|继续做|接着做)(?:吧|呀|啊)?|"
    r"(?:就)?按(?:照)?你(?:推荐|建议|说|刚才说)的(?:办|做|执行|设置|来|改|弄)(?:吧)?",
    re.I,
)
_SESSION_STATUS = re.compile(
    r"(?:(?:is|are) (?:it|that|this|you|the (?:agent|task|job|run|test|build)) "
    r"(?:done|finished|running|ready|working|started|online|up)(?: yet)?|"
    r"(?:did|have) you (?:finish|finished|start|started|delete|deleted)(?: it| that)?|"
    r"(?:any progress|how is it going|what(?:'s| is) the status))|"
    r"(?:(?:请|帮我|帮忙|你)?(?:再)?(?:去)?(?:查|看|检查|确认)(?:一?下|看|查)?[，,\s]*)?"
    r"(?:(?:你|任务|测试|构建|进程|代理|codex|claude(?: code)?|minimax(?: code)?|workbuddy|dsh|hermes)"
    r"(?:已经|在|开始|还在)?(?:开始)?(?:跑|运行|执行|启动|完成|做完|结束|好了)(?:了|了吗|了没|没有|吗|没)?|"
    r"(?:删(?:除|掉)?|完成|做完|结束|启动|开始|跑起来|好了|开机|关机|重启(?:好|完)?|上线|恢复|连上|接通|起来|"
    r"(?:下载|安装|编译|构建|打包|上传|拉取|同步|部署|复制|解压|导出|导入|更新|生成|跑|测|改|修)(?:完|好))"
    r"(?:了吗|了没|没有|没)|"
    r"好像(?:开机|关机|重启|上线|恢复|好了|完成了|跑起来|连上)了"
    r"(?:[，,\s]*(?:你)?(?:去)?(?:看看|看下|看一下|查查|查下|查一下|确认一下))?|"
    r"(?:现在)?(?:进度|进展)(?:怎么样|如何|呢)|现在怎么样了)",
    re.I,
)
# These follow-ups ask the host about its present exchange. Without a named
# object, even the best-scoring older conversation cannot identify their target.
_CONTEXT_ACTION = re.compile(
    r"(?:那么?)?(?:[这那][个件](?:问题|事|报错|错误)?)?(?:该|要)?(?:怎么|如何)(?:修(?:复|理)?|解决|处理)"
    r"(?:[这那][个件](?:问题|事)?)?(?:呢|呀|啊)?|"
    r"(?:请)?(?:帮我|帮忙)(?:修(?:复|理)?|处理|解决)(?:一下)?(?:这个(?:问题)?)?|"
    r"(?:然后|先|再|顺便)?(?:全部|都)?(?:请|帮我|帮忙)?"
    r"(?:(?:停[止掉]|升级|清[理除掉]|删[除掉]|修[复理]|改[掉动]|重[做写])(?:一?下)?(?:吧|呀|啊)?|"
    r"(?:清|删|修|改)(?:一?下(?:吧|呀|啊)?|[吧呀啊]))|"
    r"(?:请|帮我|帮忙)?(?:改好|修好|重跑|重试|再试一次|回滚|撤回|"
    r"(?:启动|重启|关闭|停止|停掉|开启|拉起|杀掉|重载)(?:一下)?(?:服务|进程|后台|程序|容器|任务|测试|构建))(?:吧|呀|啊)?|"
    r"(?:how (?:do|can|should) (?:we|i|you) |(?:please )?)(?:fix|repair|resolve) (?:this|that|it)|"
    r"why did (?:this|that|it) fail",
    re.I,
)
_UNANCHORED_STATUS = re.compile(
    r"(?:还有|还剩|剩下)(?:哪些|什么)(?:事(?:情)?|工作|任务)?(?:还)?(?:没有|没|未)(?:做完|完成|做)(?:的)?(?:吗|呢)?|"
    r"(?:现在)?还有(?:什么|啥)?问题(?:吗|没|没有|呢)?|"
    r"what(?:['’]s| is) (?:still )?(?:left(?: to do)?|unfinished)",
    re.I,
)
_PRESENCE = re.compile(
    r"(?:测试[，,：:\s]+)?(?:你?在吗|有人吗)|(?:test[, ]+)?are you there|"
    r"(?:今天|现在)?状态怎么样|how are you(?: today)?|"
    r"(?:刚才|刚)?(?:怎么|为什么)?(?:输出|回复|响应|打字|流式)?(?:突然|好像)?卡(?:了|住)(?:一下|半天)?"
    r"(?:[，,\s]*(?:是不是)?(?:网络|接口|连接)?(?:抖动|卡顿|超时|断)?了?)?|"
    r"(?:请|你|麻烦)?(?:帮我|帮忙)?(?:再)?(?:仔细|认真)?(?:把|将)?"
    r"刚才(?:上面|前面|上条|算|写|发|给|列)?的?那(?:段话|句话|段文字|几个?(?:数字|数)|条回复)"
    r"(?:再)?(?:润色|改短|压短|缩短|精简|改写|核对|检查|验算)(?:短一点|长一点|一下|一遍)?(?:对不对|准不准|有没有错)?|"
    r"(?:请|你|麻烦)?(?:再)?(?:仔细|认真)?(?:核对|检查|验算)(?:一遍|一下)"
    r"刚才(?:算|写|给|列)?的?那(?:几个?(?:数字|数)|段话|句话)(?:对不对|准不准|有没有错)?",
    re.I,
)
_LOCAL_TRANSFORM = re.compile(
    r"(?:(?:请|麻烦)?(?:帮我|帮忙)?(?:把(?:它|这个|这张图|这幅图|这段(?:话|文字)?|上面|内容))?"
    r"(?:翻译|解释|总结|概括|润色|改写|整理|校对|提取(?:文字|文本|内容)?|识别(?:文字|一下)?|ocr|"
    r"转成(?:表格|json|markdown|中文|英文))(?:一下|一遍|成中(?:文)?|成英(?:文)?)?|"
    r"(?:看看|看下|看一下|读下|读一下)(?:这张图|这幅图|这个截图|截图)|"
    r"(?:please\s+)?(?:translate|summarize|explain|polish|rewrite|transcribe|ocr)"
    r"(?:\s+(?:this|that|it|this\s+(?:image|screenshot|text)))?(?:\s+(?:into|to)\s+(?:chinese|english))?)",
    re.I,
)
_CLOSING = " \t\r\n。.!！?？,，;；~～"
_OPTION_ORDINAL = r"(?:first|second|third|last)"
_OPTION_ZH_NAME = r"(?:选(?:择)?项?|方案)\s*"
_OPTION_EN_ACTION = r"(?:go with|choose|pick) "
_OPTION_EN_NUMBER = rf"(?:one|two|three|four|five|{_OPTION_ORDINAL})"
_OPTION_SELECTION = (
    rf"就?(?:(?:{_OPTION_ZH_NAME})?(?:第[一二三四五六七八九十\d]+个|最后一个)|"
    rf"{_OPTION_ZH_NAME}(?:\d+|[a-z]|[一二三四五六七八九十]+))(?:吧|就行|好了)?|"
    rf"(?:{_OPTION_EN_ACTION})?(?:(?:option|plan) (?:\d+|[a-z]|{_OPTION_EN_NUMBER})|the {_OPTION_ORDINAL} one)|"
    rf"{_OPTION_EN_ACTION}(?:#?\d+|[a-z]|{_OPTION_EN_NUMBER})"
)
_OPTION_BACK_REFERENCE = re.compile(
    r"\b(?:it|its|this|that|they|them|their|theirs)\b|它|其|前者|后者|[这那][个台项种]",
    re.I,
)
_OPTION_ELLIPSIS = re.compile(
    r"(?:(?:and|also|then|the) )*(?:(?:what(?:['’]s| is| was| are)?|how about|what about) (?:the )?)?"
    r"(?:port(?: number)?|timeout|cost|costs|status|address|price|duration|version|size|"
    r"risks?|pros?|cons?|tradeoffs?|limits?|details?|steps?|requirements?)(?: (?:then|now))?|"
    r"(?:why|how|when|where|what)(?: (?:next|now|then|much|long))?|"
    r"(?:怎么办|怎么(?:设置|处理|用)|如何|多少|什么时候(?:上线|发布|生效|到期)?|为什么|在哪里)|"
    r"(?:那|所以|顺便(?:问下|问一下|查一下)?)?(?:什么)?"
    r"(?:端口(?:号)?|超时(?:时间)?|成本|状态|地址|价格|时长|配置|版本|时间|大小|风险|缺点|优点|细节|步骤|限制)"
    r"(?:呢|(?:是)?(?:多少|什么))?",
    re.I,
)
_CONVERSATIONAL = re.compile(
    rf"(?:(?P<acknowledgment>{_SOCIAL.pattern})|(?P<session_continuation>{_FOLLOW_THROUGH.pattern})|"
    rf"(?P<session_status>{_SESSION_STATUS.pattern})|(?P<context_action>{_CONTEXT_ACTION.pattern})|"
    rf"(?P<unanchored_followup>{_UNANCHORED_STATUS.pattern})|(?P<presence>{_PRESENCE.pattern})|"
    rf"(?P<local_transform>{_LOCAL_TRANSFORM.pattern})|(?P<option_selection>{_OPTION_SELECTION}))"
    rf"(?=[{re.escape(_CLOSING)}]|$)",
    re.I,
)
# ASCII punctuation inside a URL, file name or version need not end a clause.
_CLAUSE_END = re.compile(r"[ \t]*(?:[，；。！？]+|[.,;!?]+(?=\s|$)|\r?\n)\s*")
_QUESTION_END = re.compile(r"？+|\?+(?=\s|$)")
_OUTER_QUOTES = "\"'“”‘’「」『』"
_LOG_LEVELS = frozenset({"TRACE", "DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL", "FATAL"})
_SHELL_PROMPT = re.compile(r"(?:\$ |>>> |PS (?:[a-z]:[\\/]|\\\\|/|\.{1,2}[\\/]|~/)[^>]*>(?:\s|$))", re.I)
_STRUCTURED_LINE = re.compile(
    r'(?:Traceback \(|File "|at (?:(?:async|new) )?[\w.$<>-]+ \(|'
    r"[\w.]*(?:Error|Exception(?:Group)?)\s*:|(?:KeyboardInterrupt|SystemExit)\s*:|"
    r'[\[\]{}],?$|{\s*"|"(?:[^"\\]|\\.)*"\s*(?::|,$)|'
    r"(?:def|class|const|let|raise|return)\s+|[A-Za-z_]\w*\s*=(?!=))"
)
_TRACEBACK_FRAME = re.compile(r"(?:[~^]+\s*$|(?:if|elif|else|for|while|with|try|except|finally)\b.*:\s*$)")
_CALL_START = re.compile(r"(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\(")

# Each clause must match a local edit. A wildcard could absorb a project name
# or a second instruction with its own target.
_UI_SIZE = r"(?:\d+(?:\.\d+)?\s*(?:px|rem|em|pt|%|像素)|(?:\d+|[一二三四五六七八九十]+)号)"
_UI_EN_ATTRIBUTE = r"(?:font size|padding|margin|width|height|spacing|border|opacity|radius|gap)"
_UI_EN_TARGET = (
    r"(?:(?:this|that|the(?: current| selected)?|its) )?"
    rf"(?:button|icon|text|font|label|title|input|image|panel|card|background|colou?r|{_UI_EN_ATTRIBUTE})"
)
_UI_EN_DIRECTION = r"(?:left|right|up|down)"
_UI_EN_AMOUNT = rf"(?:slightly|a little|{_UI_SIZE})"
_UI_EN_EDIT = re.compile(
    rf"(?:please )?(?:(?:move|shift|nudge) {_UI_EN_TARGET} (?:{_UI_EN_AMOUNT} )?(?:to the )?"
    rf"{_UI_EN_DIRECTION}(?: by {_UI_SIZE})?"
    rf"|make {_UI_EN_TARGET} (?:{_UI_EN_AMOUNT} )?"
    r"(?:wider|narrower|larger|smaller|thicker|thinner|lighter|darker|brighter|dimmer)"
    rf"|(?:widen|narrow|enlarge|shrink|lighten|darken|increase|decrease|reduce) {_UI_EN_TARGET}"
    rf"(?: (?:slightly|a little|by {_UI_SIZE}))?"
    rf"|set (?:{_UI_EN_TARGET}['’]s |(?:the |its )?){_UI_EN_ATTRIBUTE} to {_UI_SIZE}"
    rf"|align (?:{_UI_EN_TARGET} )?(?:left|right|center))",
    re.I,
)
_UI_ZH_ATTRIBUTE = r"(?:字号|间距|行距|字距|[内外]?边距|背景色?|颜色|透明度|圆角|宽度|高度)"
_UI_ZH_TARGET = (
    r"(?:(?:这里|那里|[这那][个块段张行]?|当前|选中)的?)?"
    rf"(?:按钮|图标|文字|字体|标题|标签|输入框|图片|面板|卡片|边框|布局|{_UI_ZH_ATTRIBUTE})"
)
_UI_ZH_EDIT = re.compile(
    rf"(?:请)?(?:帮我|帮忙)?(?:再)?(?:把|将)?{_UI_ZH_TARGET}(?:的{_UI_ZH_ATTRIBUTE})?\s*"
    r"(?:也|再)?(?:稍微|略微|略)?"
    r"(?:(?:(?:向|往)?[上下左右](?:移(?:动)?|挪)|放大|缩小|拉宽|加宽|缩窄|"
    r"(?:调|改)[大小粗细浅深亮暗高低]|提高|降低)"
    rf"(?:\s*(?:{_UI_SIZE}|一点|一些|一下))?|(?:向?[左右]对齐|居中)|(?:设置|设|调)(?:为|到)\s*{_UI_SIZE})"
)
_UI_CLAUSE_BREAK = re.compile(r"[，,、;；]+(?:\s*\band\b)?|\band\b", re.I)
_UI_MEMORY_CUE = re.compile(
    r"风格|喜欢|偏好|习惯|以前|之前|上次|记得|规定|原则|约定|规范|标准|"
    r"\b(?:prefer\w*|favou?rite|previously|earlier|last time|remember\w*|decided|convention|"
    r"standard|brand|theme|design system|style guide)\b",
    re.I,
)
_STANDALONE_UI_SIZE = re.compile(rf"(?<![a-z0-9_./-]){_UI_SIZE}(?![a-z0-9_./-])", re.I)


class _Clock(Protocol):
    """The recall request's monotonic clock."""

    def monotonic(self) -> float: ...


def _conversation_reason(text: str) -> str | None:
    """Recognize only complete sequences of conversational intents."""
    tail = text.strip(_CLOSING)
    reasons = set()
    while tail:
        match = _CONVERSATIONAL.match(tail)
        if match is None:
            return None
        remainder = tail[match.end() :]
        if match.lastgroup == "option_selection" and (
            text.rstrip().endswith(("?", "？")) or remainder.lstrip().startswith(("?", "？"))
        ):
            return None
        reasons.add(match.lastgroup)
        tail = remainder.lstrip(_CLOSING)
    return next(
        (
            reason
            for reason in (
                "option_selection",
                "local_transform",
                "context_action",
                "unanchored_followup",
                "session_status",
                "session_continuation",
                "presence",
            )
            if reason in reasons
        ),
        "acknowledgment",
    )


def _has_no_indexed_topic(text: str) -> bool:
    """Whether ``text`` (trimmed of closing punctuation) holds at most one character and zero index terms."""
    return len(text.strip(_CLOSING)) <= 1


def _terminal_leader(token: str) -> bool:
    """Identify a timestamp, severity tag, or path in the first terminal column."""
    stamp = token.lstrip("[")
    if stamp[4:5] == stamp[7:8] == "-" and stamp[:10].replace("-", "").isdigit():
        return True
    if stamp[2:3] == stamp[5:6] == ":" and stamp[:8].replace(":", "").isdigit():
        return True
    severity = token.strip("[]:")
    if severity in _LOG_LEVELS or (token.startswith("[") and severity.upper() in _LOG_LEVELS):
        return True
    return len(token) > 1 and (
        token.startswith(("/", "./", "../", "~/", "\\\\")) or (token[0].isalpha() and token[1:3] in (":\\", ":/"))
    )


def _structured_paste_line(raw: str) -> bool:
    """Find positive structural evidence in a nonempty line of pasted output."""
    line = raw.strip()
    if _terminal_leader(line.split(maxsplit=1)[0]) or _SHELL_PROMPT.match(line):
        return True
    if line.strip(_OUTER_QUOTES).rstrip().endswith(("?", "？")):
        return False
    if line.startswith("```") or _STRUCTURED_LINE.match(line):
        return True
    if raw[0].isspace() and _TRACEBACK_FRAME.match(line):
        return True
    expression = line.removesuffix(";")
    if not (_CALL_START.match(expression) and expression.endswith(")")):
        return False
    try:
        return isinstance(ast.parse(expression, mode="eval").body, ast.Call)
    except SyntaxError:
        return False


def _has_paste_question(text: str) -> bool:
    """Identify authored questions even when they omit terminal punctuation."""
    return "?" in text or "？" in text or asks_without_answering(text)


def _paste_block_size(lines: list[str], start: int, stop: int, structured: int) -> int:
    """Count removable characters when a span meets the size and density floors."""
    if stop - start < 10 or 3 * structured < 2 * (stop - start):
        return 0
    size = sum(len(line) + 1 for line in lines[start:stop]) - 1
    return size if size >= 600 else 0


def _structured_paste_blocks(lines: list[str]) -> Iterator[tuple[int, int, int]]:
    """Join short continuation gaps between structured runs and yield qualifying spans."""
    start = stop = count = 0
    for structured, group in groupby(enumerate(lines), key=lambda row: _structured_paste_line(row[1])):
        if not structured:
            continue
        run = list(group)
        first, last = run[0][0], run[-1][0] + 1
        gap = lines[stop:first]
        if count:
            separated = len(gap) > 2 or any(map(_has_paste_question, gap))
            # Keep author framing between independently identifiable blocks.
            if separated or _paste_block_size(lines, first, last, len(run)):
                size = _paste_block_size(lines, start, stop, count)
                if size:
                    yield start, stop, size
                if separated or size:
                    count = 0
        if not count:
            start = first
        stop = last
        count += len(run)
    if size := _paste_block_size(lines, start, stop, count):
        yield start, stop, size


def _strip_unmarked_paste_blocks(query: str) -> str | None:
    """Return the short authored question and framing left after removing structured blocks."""
    if not 600 <= len(query) <= RECALL_QUERY_CHARS:
        return None
    lines = [line for line in query.splitlines() if line.strip()]
    kept: list[str] = []
    cursor = removed = 0
    for start, stop, size in _structured_paste_blocks(lines):
        kept.extend(lines[cursor:start])
        cursor = stop
        removed += size
    kept.extend(lines[cursor:])
    authored = "\n".join(kept).strip()
    if authored and authored[0] in _OUTER_QUOTES and authored[-1] in _OUTER_QUOTES:
        authored = authored.strip(_OUTER_QUOTES).strip()
    if (
        2 <= len(authored) <= 512
        and removed >= max(600, 3 * len(authored))
        and not all(map(_structured_paste_line, kept))
        and _has_paste_question(authored)
    ):
        return authored
    return None


def compact_pasted_query(query: str, *, infer_unmarked: bool = True) -> str:
    """Keep visible authored framing outside host ``<pasted_content>`` / ``<pasted-text>`` blocks.

    When the whole message sits inside pasted tags, retain at most its first two
    non-empty lines. Untagged structured pastes may supply a short authored question
    with framing. Callers with a separate oversized-input policy can disable inference.
    """
    visible = without_private(query)[0] if "<" in query else query
    spans = tuple(iter_pasted_tags(visible)) if "<" in visible else ()
    if not spans:
        return (_strip_unmarked_paste_blocks(visible) or query) if infer_unmarked else query
    outside_parts: list[str] = []
    inner_parts: list[str] = []
    depth = 0
    outside_start = 0
    inner_start = 0
    for tag_start, tag_end, closing in spans:
        if not closing:
            if depth == 0:
                outside_parts.append(visible[outside_start:tag_start])
                inner_start = tag_end
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0:
                inner_parts.append(visible[inner_start:tag_start])
                outside_start = tag_end
    if depth == 0:
        outside_parts.append(visible[outside_start:])
    else:
        inner_parts.append(visible[inner_start:])
    outside = " ".join(part.strip() for part in outside_parts if part.strip()).strip()
    if outside:
        return outside
    lines = [line.strip() for part in inner_parts for line in part.splitlines() if line.strip()]
    summary = "\n".join(lines[:2])[:240].strip()
    return summary or visible


def _unbound_ui_edit(text: str, context: TrustedContext | None) -> bool:
    """Identify a complete deictic style edit whose subject lives on the current screen."""
    if context is not None and context.project_id is not None:
        return False
    if len(text) > 200 or "?" in text or "？" in text:
        return False
    if asks_without_answering(text) or _UI_MEMORY_CUE.search(text):
        return False
    edit = " ".join(text.strip(_CLOSING).split())
    # Consume standalone measurements without letting a unit suffix hide a code identifier.
    subject = _STANDALONE_UI_SIZE.sub(" ", edit)
    return not (code_identifiers(subject) or hard_identifiers(subject)) and all(
        _UI_EN_EDIT.fullmatch(clause.strip()) or _UI_ZH_EDIT.fullmatch(clause.strip())
        for clause in _UI_CLAUSE_BREAK.split(edit)
    )


def _option_has_independent_topic(body: str) -> bool:
    """Keep the selected option when the next clause needs it as its subject."""
    topic = " ".join(body.strip(_CLOSING).split())
    return len(topic) > 1 and _OPTION_BACK_REFERENCE.search(topic) is None and _OPTION_ELLIPSIS.fullmatch(topic) is None


def automatic_query_topic(query: str) -> str:
    """Keep the named question verbatim when standalone conversational clauses surround it."""
    query = compact_pasted_query(query)
    start = len(query) - len(query.lstrip())
    topic = 0
    while match := _CONVERSATIONAL.match(query, start):
        # An adjacent clause can supply the object or constraints of an action.
        if match.lastgroup in {"context_action", "session_continuation"}:
            break
        boundary = _CLAUSE_END.match(query, match.end())
        if match.end() == len(query) or (boundary and boundary.end() == len(query)):
            return query
        if boundary is None:
            break
        if match.lastgroup == "option_selection" and (
            _QUESTION_END.search(query, match.end(), boundary.end())
            or not _option_has_independent_topic(query[boundary.end() :])
        ):
            break
        topic = start = boundary.end()
    # A slash at the start denotes a host command. A path following a preamble
    # is part of the user's question and must not turn into such a command.
    body = query if query.startswith("/", topic) else query[topic:]
    # A follow-up after a statement can supply its only question ("The pump
    # leaks. How do we fix this?"). Trim a tail only after an actual question.
    end = len(body)
    for mark in reversed(tuple(_QUESTION_END.finditer(body))):
        tail = body[mark.end() : end].strip()
        if not tail:
            continue
        if _conversation_reason(tail) not in {"acknowledgment", "unanchored_followup", "session_status", "presence"}:
            break
        end = mark.end()
    return body[:end]


def _prior_prompt(tx, context: TrustedContext, current_source_refs, *, deadline, clock) -> bool:
    """Find one eligible prior prompt in this session within the request's deadline."""
    conn = tx._check()

    def expired():
        return deadline is not None and clock.monotonic() >= deadline

    if expired():
        raise ContractError("DEADLINE_EXCEEDED")
    interruptible = deadline is not None and callable(getattr(conn, "set_progress_handler", None))
    if interruptible:
        conn.set_progress_handler(lambda: int(expired()), 1000)
    excluded = ""
    if current_source_refs:
        excluded = f" AND event_id || '@' || source_revision NOT IN ({','.join('?' for _ in current_source_refs)})"
    try:
        # Read-only access can precede the initialization that supplies this
        # optional index. When present, prefer it over the broad scope/role index.
        indexed = conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='source_session'").fetchone()
        table = "source_events INDEXED BY source_session" if indexed else "source_events"
        for scope in sorted(context.allowed_scope_ids):
            prior = conn.execute(
                f"""SELECT 1 FROM {table} WHERE session_id=? AND scope_id=? AND entry_id=? AND role='user'
                  AND COALESCE(source_original_origin,origin)='human_direct'
                  AND project_id IS ? AND branch_id IS ? AND read_blocked=0{excluded} LIMIT 1""",
                (
                    context.session_id,
                    scope,
                    context.entry_id or "local",
                    context.project_id,
                    context.branch_id,
                    *current_source_refs,
                ),
            ).fetchone()
            if expired():
                raise ContractError("DEADLINE_EXCEEDED")
            if prior is not None:
                return True
    except sqlite3.OperationalError as exc:
        if interruptible and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise ContractError("DEADLINE_EXCEEDED") from exc
        raise
    finally:
        if interruptible:
            conn.set_progress_handler(None, 0)
    return False


def automatic_recall_route(
    query: str | None,
    *,
    tx=None,
    context: TrustedContext | None = None,
    current_source_refs: tuple[str, ...] = (),
    deadline: float | None = None,
    clock: _Clock = time,
) -> str | None:
    """Choose ordinary recall, a current-task lookup, or a reason to skip injection.

    A first prompt may resume a task from another session. The host can have
    captured it already, so its own source segments do not count as a prior turn.
    """
    text = unicodedata.normalize("NFKC", query or "").strip()
    if not text:
        return "blank_prompt"
    if text.startswith("/"):
        command = text.split(None, 1)[0]
        if command == "/" or ("/" not in command[1:] and not command[1:].startswith(".")):
            return "slash_command"
    cleaned = strip_attachment_placeholders(text)
    if not cleaned:
        return "unanchored_followup"
    text = cleaned
    reason = _conversation_reason(text) if text.strip(_CLOSING) else None
    if reason in {"presence", "option_selection", "acknowledgment", "local_transform"} or (
        reason is None and _unbound_ui_edit(text, context)
    ):
        return "acknowledgment" if reason == "acknowledgment" else "unanchored_followup"
    if reason is None or tx is None or context is None or not context.allowed_scope_ids:
        return "no_indexed_topic" if _has_no_indexed_topic(text) else None
    prior = _prior_prompt(tx, context, current_source_refs, deadline=deadline, clock=clock)
    if reason in {"context_action", "unanchored_followup"}:
        return "unanchored_followup" if prior else "current_task_only"
    if prior:
        return reason
    return (
        "current_task_only"
        if reason in {"session_continuation", "session_status"}
        else ("no_indexed_topic" if _has_no_indexed_topic(text) else None)
    )


def automatic_recall_skip_reason(query: str | None, **session) -> str | None:
    """Expose only reasons to skip to hosts that do not perform retrieval here."""
    route = automatic_recall_route(query, **session)
    return None if route == "current_task_only" else route
