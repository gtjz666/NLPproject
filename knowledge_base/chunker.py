"""
文本分块器
智能切分文档为语义完整的块
"""
import re

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_by_paragraph(text: str) -> list[str]:
    """
    按段落切分文本
    
    Args:
        text: 原始文本
    
    Returns:
        list[str]: 段落列表
    """
    # 按双换行符切分段落
    paragraphs = re.split(r'\n\s*\n', text)
    # 去除空白段落
    return [p.strip() for p in paragraphs if p.strip()]


def split_by_sentence(text: str) -> list[str]:
    """
    按句子切分文本
    
    Args:
        text: 文本
    
    Returns:
        list[str]: 句子列表
    """
    # 匹配中英文句号、问号、感叹号
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    return [s.strip() for s in sentences if s.strip()]


def _extract_tail_overlap(text: str, max_chars: int) -> str:
    """
    从文本尾部提取重叠片段。
    优先在句子或空白边界开始，避免从词中间截断。
    """
    if max_chars <= 0 or not text:
        return ""

    if len(text) <= max_chars:
        return text

    tail = text[-max_chars:]

    # 先在尾部窗口中寻找句子边界
    for i, ch in enumerate(tail):
        if ch in "。！？.!?;；":
            candidate = tail[i + 1:].strip()
            if candidate:
                return candidate

    # 找不到句子边界，尝试在空白边界开始
    for i, ch in enumerate(tail):
        if ch in " \n\t\r":
            candidate = tail[i + 1:].strip()
            if candidate:
                return candidate

    return tail


def split_text(
    text: str, chunk_size: int | None = None, chunk_overlap: int | None = None
) -> list[str]:
    """
    智能文本分块

    策略：
    1. 优先按段落切分
    2. 段落过长时按句子切分
    3. 合并小段落到 chunk_size 上限
    4. 相邻 chunk 按句子边界保留 overlap，避免语义断裂
    """
    chunk_size = CHUNK_SIZE if chunk_size is None else chunk_size
    chunk_overlap = CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能为负数")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    if not text.strip():
        return []

    # 第一步：按段落切分
    paragraphs = split_by_paragraph(text)

    # 第二步：处理过长段落，按句子切分
    segments = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            segments.append(para)
        else:
            # 段落过长，按句子切分
            sentences = split_by_sentence(para)
            segments.extend(sentences)

    # 第三步：合并小段落到 chunk_size
    chunks = []
    current_chunk = ""

    for segment in segments:
        # 如果当前 chunk 为空，直接添加
        if not current_chunk:
            current_chunk = segment
        # 如果添加此段落后不超过 chunk_size，则合并
        elif len(current_chunk) + 1 + len(segment) <= chunk_size:
            current_chunk += "\n" + segment
        # 否则保存当前 chunk，开始新的 chunk
        else:
            chunks.append(current_chunk)
            # 保留 overlap：按句子边界从当前 chunk 末尾取内容
            if chunk_overlap > 0:
                overlap_text = _extract_tail_overlap(current_chunk, chunk_overlap)
                if overlap_text:
                    current_chunk = overlap_text + "\n" + segment
                else:
                    current_chunk = segment
            else:
                current_chunk = segment

    # 添加最后一个 chunk
    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """
    批量处理文档分块
    
    Args:
        documents: [{"content": str, "source": str}, ...]
        chunk_size: 目标块大小
        chunk_overlap: 重叠大小
    
    Returns:
        list[dict]: [{"content": str, "source": str, "chunk_index": int}, ...]
    """
    all_chunks = []
    source_counters: dict[str, int] = {}
    
    for doc in documents:
        chunks = split_text(
            doc["content"], 
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap
        )
        source = doc["source"]
        metadata = dict(doc.get("metadata") or {})
        next_index = source_counters.get(source, 0)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "content": chunk,
                "source": source,
                "chunk_index": next_index + i,
                "metadata": metadata.copy(),
            })
        source_counters[source] = next_index + len(chunks)
    
    return all_chunks
