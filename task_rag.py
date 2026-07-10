"""
作业五：本地 RAG（检索增强生成）案例

功能：
1. 使用 SQLite 数据库存储知识库（替代 txt 文件）
2. 文档分块（chunking），支持重叠，分块结果存入数据库
3. 纯本地 TF-IDF 向量化（无需调用外部 Embedding API）
4. 使用余弦相似度进行语义检索
5. 将检索结果作为上下文，调用 DeepSeek Chat API 生成回答
6. 提供完整的演示和交互式查询

纯标准库实现，无需安装任何第三方包。
「本地」体现在：知识库存储在本地 SQLite 数据库，检索完全在本地完成。
"""

import os
import sys
import json
import math
import re
import sqlite3
import collections
import urllib.request
import urllib.error


# ============================================================
# 配置区
# ============================================================
API_KEY = "sk-985244ef0f124b88be9d699deff56e13"
CHAT_URL = "https://api.deepseek.com/v1/chat/completions"
CHAT_MODEL = "deepseek-chat"
DB_PATH = "rag_knowledge.db"        # SQLite 数据库文件
CHUNK_SIZE = 300                     # 分块大小（字符数）
CHUNK_OVERLAP = 50                   # 分块重叠（字符数）
TOP_K = 3                            # 默认检索结果数量


# ============================================================
# 工具函数：调用 DeepSeek Chat API（只用于最终生成回答）
# ============================================================
def call_chat(messages, temperature=0.7):
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        CHAT_URL, data=data,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        print(f"  HTTP 错误: {e.code} - {e.reason}")
        print(f"  响应: {e.read().decode('utf-8')}")
        raise
    except Exception as e:
        print(f"  请求失败: {e}")
        raise


# ============================================================
# 第一部分：数据库初始化与知识库填充
# ============================================================

# ---------- 知识库原始数据 ----------
# 直接以结构化数据的形式定义，写入 SQLite 数据库
KNOWLEDGE_DATA = [
    {
        "file_name": "01_python_basics.txt",
        "title": "Python 编程语言基础",
        "content": """Python 是一种高级、解释型、通用编程语言，由 Guido van Rossum 于 1991 年首次发布。
Python 的设计哲学强调代码的可读性和简洁性，其语法允许程序员用更少的代码表达想法。

核心特性：
1. 动态类型系统：变量不需要声明类型，在运行时自动推断
2. 自动内存管理：通过垃圾回收机制自动管理内存
3. 丰富的标准库：Python 自带"电池内置"（Batteries Included）的大量标准库
4. 面向对象：支持类、继承、多态等面向对象特性
5. 函数式编程：支持 lambda 表达式、map、filter、reduce 等函数式编程工具

常用数据类型：
- int: 整数类型，支持任意精度
- float: 浮点数，双精度（64位）
- str: 字符串，不可变的 Unicode 字符序列
- list: 列表，可变的元素序列
- tuple: 元组，不可变的元素序列
- dict: 字典，键值对映射
- set: 集合，无序不重复元素

Python 的应用领域非常广泛：
- Web 开发（Django、Flask、FastAPI）
- 数据科学和机器学习（NumPy、Pandas、Scikit-learn、TensorFlow、PyTorch）
- 自动化脚本和运维
- 人工智能和自然语言处理
- 游戏开发（Pygame）
- 桌面应用（PyQt、Tkinter）"""
    },
    {
        "file_name": "02_deep_learning.txt",
        "title": "深度学习入门",
        "content": """深度学习是机器学习的一个子领域，它使用包含多个隐藏层的人工神经网络来学习数据的层次化特征表示。

神经网络基础：
- 神经元：最基本的计算单元，接收输入，进行加权求和，通过激活函数输出
- 激活函数：ReLU、Sigmoid、Tanh 等，引入非线性变换
- 层：多个神经元组成一层，常见的有全连接层、卷积层、循环层
- 损失函数：衡量模型预测与真实值之间的差距，如均方误差（MSE）、交叉熵
- 优化器：更新网络权重的算法，如 SGD、Adam、RMSprop

常见深度学习架构：
1. 卷积神经网络（CNN）：
   - 主要用于图像处理任务
   - 核心操作：卷积、池化、全连接
   - 代表模型：AlexNet、VGG、ResNet、EfficientNet

2. 循环神经网络（RNN）及其变体：
   - 用于序列数据，如文本、时间序列
   - LSTM（长短期记忆网络）解决长期依赖问题
   - GRU（门控循环单元）是 LSTM 的简化版本

3. Transformer：
   - 基于自注意力机制（Self-Attention）的架构
   - BERT：双向编码器表示，用于理解任务
   - GPT：生成式预训练模型，用于生成任务
   - 彻底改变了 NLP 领域，并扩展到计算机视觉（ViT）

训练流程：
1. 数据准备：收集、清洗、标注、增强
2. 模型设计：选择架构，定义层结构
3. 训练：前向传播 → 计算损失 → 反向传播 → 更新权重
4. 评估：在验证集和测试集上评估性能
5. 调优：调整超参数，改进模型"""
    },
    {
        "file_name": "03_world_geography.txt",
        "title": "世界地理知识",
        "content": """七大洲：
1. 亚洲：面积最大的洲，约 4458 万平方公里
   - 人口最多的洲，超过 46 亿
   - 最高峰：珠穆朗玛峰（8848.86 米）
   - 最大国家：俄罗斯（部分在欧洲）、中国、印度

2. 非洲：面积第二大洲，约 3022 万平方公里
   - 人口约 14 亿
   - 最长河流：尼罗河（6650 公里）
   - 最大沙漠：撒哈拉沙漠（约 940 万平方公里）

3. 北美洲：约 2471 万平方公里
   - 主要国家：美国、加拿大、墨西哥

4. 南美洲：约 1784 万平方公里
   - 最大河流：亚马逊河（流量最大）
   - 最大雨林：亚马逊雨林（"地球之肺"）

5. 南极洲：约 1420 万平方公里
   - 最寒冷的大陆，记录最低温 -89.2°C

6. 欧洲：约 1018 万平方公里
   - 主要山脉：阿尔卑斯山
   - 欧盟是最大的区域经济组织

7. 大洋洲：约 851 万平方公里
   - 最小的大洲
   - 主要国家：澳大利亚、新西兰
   - 拥有世界上最大的珊瑚礁系统：大堡礁

四大洋：
- 太平洋：最大最深，面积约 1.65 亿平方公里
- 大西洋：第二大洋，面积约 1.06 亿平方公里
- 印度洋：第三大洋，面积约 7056 万平方公里
- 北冰洋：最小最浅，面积约 1409 万平方公里"""
    },
    {
        "file_name": "04_llm_intro.txt",
        "title": "大语言模型（LLM）介绍",
        "content": """大语言模型（Large Language Model，LLM）是基于深度学习的大规模神经网络模型，
经过海量文本数据训练，能够理解和生成人类语言。

发展历程：
- 2017年：Google 提出 Transformer 架构（"Attention Is All You Need"）
- 2018年：OpenAI 发布 GPT-1，Google 发布 BERT
- 2019年：OpenAI 发布 GPT-2（15亿参数）
- 2020年：OpenAI 发布 GPT-3（1750亿参数），展示强大的少样本学习能力
- 2022年：ChatGPT 发布，基于 GPT-3.5，通过 RLHF 实现对齐
- 2023年：GPT-4、Claude、LLaMA 等模型涌现
- 2024年：DeepSeek-V2、Llama 3、Qwen 2 等开源模型崛起

核心技术：
1. Transformer：自注意力（Self-Attention）机制
   - 多头注意力（Multi-Head Attention）
   - 位置编码（Positional Encoding）
   - 前馈神经网络（FFN）
2. 预训练 + 微调范式
3. RLHF：基于人类反馈的强化学习

RAG（Retrieval-Augmented Generation，检索增强生成）：
RAG 是一种将信息检索与文本生成相结合的框架。
工作原理：
1. 将外部文档切分成小块，并转换为向量（嵌入）存储
2. 用户提问时，将问题也转为向量，在知识库中检索最相关的文档片段
3. 将检索到的片段作为上下文，与问题一起提交给 LLM
4. LLM 基于提供的上下文生成答案

RAG 的优势：
- 减少模型幻觉，提高回答准确性
- 可引入实时/私域知识而无需重新训练模型
- 支持知识溯源，回答可以引用原文
- 成本远低于微调"""
    },
]


def get_db_path():
    """获取数据库文件的绝对路径"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, DB_PATH)


def init_database(force_rebuild=False):
    """
    初始化 SQLite 数据库。

    创建表结构：
      - documents:   原始文档（id, file_name, title, content）
      - chunks:      分块结果（id, document_id, chunk_index, chunk_id, text）
      - index_cache: 向量索引缓存（单行存储 vocab 和 vectors）

    如果数据库已存在且 force_rebuild=False，则直接返回连接。
    """
    db_path = get_db_path()

    # 如果强制重建，删除旧库
    if force_rebuild and os.path.exists(db_path):
        os.remove(db_path)
        print("  ♻️  已删除旧数据库，准备重建")

    # 连接数据库（自动创建）
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # 创建表
    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name   TEXT    NOT NULL,
            title       TEXT    NOT NULL,
            content     TEXT    NOT NULL,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id    INTEGER NOT NULL,
            chunk_index    INTEGER NOT NULL,
            chunk_id       TEXT    NOT NULL UNIQUE,
            text           TEXT    NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        );

        CREATE TABLE IF NOT EXISTS index_cache (
            key    TEXT PRIMARY KEY,
            value  TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def populate_knowledge_base(conn):
    """
    将 KNOWLEDGE_DATA 写入 documents 表（如有数据则跳过）。
    """
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) AS cnt FROM documents")
    count = cursor.fetchone()["cnt"]

    if count > 0:
        print(f"   ℹ️  知识库已有 {count} 篇文档，跳过写入")
        return count

    for doc in KNOWLEDGE_DATA:
        cursor.execute(
            "INSERT INTO documents (file_name, title, content) VALUES (?, ?, ?)",
            (doc["file_name"], doc["title"], doc["content"]),
        )
    conn.commit()
    print(f"   ✅ 已写入 {len(KNOWLEDGE_DATA)} 篇文档到数据库")
    return len(KNOWLEDGE_DATA)


# ============================================================
# 第二部分：分块处理（结果写入 chunks 表）
# ============================================================
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    将文本切分成重叠的块。
    按段落分割，段落合并为不超过 chunk_size 字符的块，相邻块重叠 overlap 字符。
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    segments = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            segments.append(para)
        else:
            sentences = re.split(r'(?<=[。！？.!?])', para)
            segments.extend(s for s in sentences if s.strip())

    chunks = []
    current_chunk = ""
    for seg in segments:
        if len(seg) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
            for i in range(0, len(seg), chunk_size - overlap):
                c = seg[i:i + chunk_size]
                if c.strip():
                    chunks.append(c.strip())
            current_chunk = ""
            continue
        if current_chunk and len(current_chunk) + len(seg) + 1 > chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = (current_chunk[-overlap:] + "\n" + seg) if overlap > 0 and len(current_chunk) > overlap else seg
        else:
            current_chunk = (current_chunk + "\n" + seg).strip() if current_chunk else seg
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


def build_chunks(conn):
    """
    从 documents 表读取文档，分块后写入 chunks 表。
    如果 chunks 表已有数据则跳过。
    """
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) AS cnt FROM chunks")
    if cursor.fetchone()["cnt"] > 0:
        print("   ℹ️  分块数据已存在，跳过")
        return

    cursor.execute("SELECT id, file_name, content FROM documents")
    docs = cursor.fetchall()

    total_chunks = 0
    for doc in docs:
        doc_id = doc["id"]
        file_name = doc["file_name"]
        raw_chunks = chunk_text(doc["content"])

        for idx, text in enumerate(raw_chunks):
            chunk_id = f"{file_name}#{idx}"
            cursor.execute(
                "INSERT INTO chunks (document_id, chunk_index, chunk_id, text) VALUES (?, ?, ?, ?)",
                (doc_id, idx, chunk_id, text),
            )
            total_chunks += 1

    conn.commit()
    print(f"   ✅ 分块完成：共 {total_chunks} 个文本块")


# ============================================================
# 第三部分：本地 TF-IDF 向量化（纯标准库）
# ============================================================
def tokenize(text):
    """中文单字 + 英文词 分词"""
    eng = re.findall(r'[a-zA-Z0-9]+', text.lower())
    cjk = re.findall(r'[\u4e00-\u9fff\u3400-\u4dbf]', text)
    return eng + cjk


def compute_tf(tokens):
    """计算词频（对数归一化）：tf = 1 + log(count)"""
    counter = collections.Counter(tokens)
    return {t: 1 + math.log(c) for t, c in counter.items()}


def compute_idf(all_tokens_list):
    """计算逆文档频率：idf = 1 + log(N / (1 + df))"""
    N = len(all_tokens_list)
    df = collections.Counter()
    for tokens in all_tokens_list:
        for t in set(tokens):
            df[t] += 1
    return {t: 1 + math.log(N / (1 + c)) for t, c in df.items()}


def compute_tfidf_vector(tf, idf):
    """计算 TF-IDF 向量（稀疏表示）"""
    return {t: tf[t] * idf.get(t, 0) for t in tf}


def build_vocab(tfidf_vectors):
    """构建全局词表"""
    terms = sorted({t for v in tfidf_vectors for t in v})
    return {t: i for i, t in enumerate(terms)}


def sparse_to_dense(sparse_vec, vocab, dim=None):
    """稀疏向量转稠密向量"""
    if dim is None:
        dim = len(vocab)
    dense = [0.0] * dim
    for term, w in sparse_vec.items():
        idx = vocab.get(term)
        if idx is not None and idx < dim:
            dense[idx] = w
    return dense


def cosine_similarity(a, b):
    """余弦相似度"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ============================================================
# 第四部分：RAG 引擎（基于 SQLite）
# ============================================================
class RAGEngine:
    """
    RAG 引擎，知识库存储在 SQLite 数据库中。
    - 检索：纯本地 TF-IDF + 余弦相似度
    - 生成：DeepSeek Chat API
    """

    def __init__(self, top_k=TOP_K):
        self.top_k = top_k
        self.conn = None
        self.is_built = False

        # TF-IDF 模型（构建后填充）
        self.vocab = {}
        self.doc_vectors = []
        self.chunk_texts = []

    # ---------- 数据库连接 ----------

    def _get_conn(self):
        if self.conn is None:
            self.conn = init_database()
        return self.conn

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None

    # ---------- 初始化（建库 + 分块 + 索引） ----------

    def initialize(self, force_rebuild=False):
        """
        完整的初始化流程：
        1. 初始化数据库（建表）
        2. 写入知识库文档
        3. 分块并写入 chunks 表
        4. 从数据库读取分块，构建 TF-IDF 索引
        """
        print("\n📦 【阶段一】初始化 SQLite 数据库")
        print("─" * 60)
        conn = self._get_conn()
        print(f"  📂 数据库: {get_db_path()}")

        print("\n📝 【阶段二】写入知识库文档")
        print("─" * 60)
        populate_knowledge_base(conn)

        print("\n🔪 【阶段三】文档分块")
        print("─" * 60)
        build_chunks(conn)

        print("\n📊 【阶段四】构建 TF-IDF 向量索引")
        print("─" * 60)
        self._build_tfidf_index(force_rebuild)

    # ---------- TF-IDF 索引构建 ----------

    def _build_tfidf_index(self, force_rebuild=False):
        """从数据库读取分块 → 分词 → TF-IDF → 缓存到 index_cache 表"""
        conn = self._get_conn()
        cursor = conn.cursor()

        # 如果不是强制重建，尝试从缓存加载
        if not force_rebuild:
            loaded = self._load_index_from_cache(cursor)
            if loaded:
                return

        # 从 chunks 表读取所有文本
        cursor.execute("SELECT chunk_id, text FROM chunks ORDER BY id")
        rows = cursor.fetchall()
        self.chunk_texts = [(r["chunk_id"], r["text"]) for r in rows]

        print(f"  📄 从数据库读取了 {len(self.chunk_texts)} 个文本块")

        # 分词
        all_tokens = [tokenize(text) for _, text in self.chunk_texts]

        # 计算 IDF
        idf = compute_idf(all_tokens)

        # 计算每个块的 TF-IDF 向量
        tfidf_vectors = []
        for tokens in all_tokens:
            tf = compute_tf(tokens)
            tfidf_vectors.append(compute_tfidf_vector(tf, idf))

        # 构建词表并转为稠密向量
        self.vocab = build_vocab(tfidf_vectors)
        self.doc_vectors = [sparse_to_dense(v, self.vocab) for v in tfidf_vectors]
        self.is_built = True

        print(f"  ✅ 索引构建完成：词表 {len(self.vocab)} 个词，"
              f"向量维度 {len(self.doc_vectors[0])}")

        # 缓存到数据库
        self._save_index_to_cache(conn)

    def _save_index_to_cache(self, conn):
        """将 TF-IDF 索引缓存到 index_cache 表"""
        cursor = conn.cursor()
        cache_data = {
            "vocab": self.vocab,
            "doc_vectors": self.doc_vectors,
            "chunk_texts": self.chunk_texts,
        }
        json_str = json.dumps(cache_data, ensure_ascii=False)
        cursor.execute(
            "INSERT OR REPLACE INTO index_cache (key, value) VALUES (?, ?)",
            ("tfidf_index", json_str),
        )
        conn.commit()
        print(f"  💾 TF-IDF 索引已缓存到数据库")

    def _load_index_from_cache(self, cursor):
        """尝试从 index_cache 表加载缓存的 TF-IDF 索引"""
        cursor.execute(
            "SELECT value FROM index_cache WHERE key = ?", ("tfidf_index",)
        )
        row = cursor.fetchone()
        if not row:
            return False

        try:
            data = json.loads(row["value"])
            self.vocab = data["vocab"]
            self.doc_vectors = data["doc_vectors"]
            self.chunk_texts = data["chunk_texts"]
            self.is_built = True
            print(f"  📂 从数据库缓存加载 TF-IDF 索引："
                  f"{len(self.chunk_texts)} 个块，词表 {len(self.vocab)} 个词")
            return True
        except (json.JSONDecodeError, KeyError, TypeError):
            return False

    # ---------- 检索 ----------

    def retrieve(self, query, top_k=None):
        """本地 TF-IDF 检索，返回 top_k 个最相关文本块"""
        if not self.is_built:
            raise RuntimeError("索引未构建，请先调用 initialize()")

        top_k = top_k or self.top_k

        # 查询分词 + TF-IDF 向量化
        q_tokens = tokenize(query)
        q_tf = compute_tf(q_tokens)
        q_sparse = {}
        for t, v in q_tf.items():
            if t in self.vocab:
                q_sparse[t] = v
        q_dense = sparse_to_dense(q_sparse, self.vocab)

        # 计算相似度
        scored = []
        for idx, dvec in enumerate(self.doc_vectors):
            score = cosine_similarity(q_dense, dvec)
            scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored[:top_k]:
            chunk_id, text = self.chunk_texts[idx]
            results.append({
                "chunk_id": chunk_id,
                "text": text,
                "score": round(score, 4),
            })
        return results

    # ---------- 生成回答 ----------

    def query(self, question, top_k=None, show_context=True):
        """
        完整 RAG：检索 + 生成。
        """
        print("\n" + "=" * 70)
        print(f"❓ 问题: {question}")
        print("=" * 70)

        # 第一步：检索
        print("\n📡 第一步：本地 TF-IDF 检索（来自 SQLite 数据库）")
        results = self.retrieve(question, top_k=top_k)

        if show_context:
            print(f"\n📄 检索到 {len(results)} 个相关片段:\n")
            for i, r in enumerate(results, 1):
                print(f"  [{i}] (来源: {r['chunk_id']}, 相似度: {r['score']:.4f})")
                preview = r["text"][:150] + "..." if len(r["text"]) > 150 else r["text"]
                print(f"      {preview}\n")

        # 第二步：生成
        print("🤖 第二步：调用 DeepSeek Chat API 生成回答")
        context = "\n\n---\n\n".join(
            f"[来源: {r['chunk_id']}]\n{r['text']}" for r in results
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个基于本地知识库的智能问答助手。\n"
                    "请根据以下提供的知识库内容回答用户的问题。\n"
                    "如果知识库中没有足够的信息，请如实告诉用户你不知道。\n"
                    "回答时请引用信息来源（文件名）。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"【知识库上下文】\n{context}\n\n"
                    f"【用户问题】\n{question}\n\n"
                    f"请基于以上知识库内容回答。"
                ),
            },
        ]
        return call_chat(messages, temperature=0.5)

    # ---------- 统计 ----------

    def stats(self):
        """从数据库读取统计信息"""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) AS cnt FROM documents")
        doc_count = cursor.fetchone()["cnt"]
        cursor.execute("SELECT COUNT(*) AS cnt FROM chunks")
        chunk_count = cursor.fetchone()["cnt"]
        return {
            "documents": doc_count,
            "chunks": chunk_count,
            "vocab_size": len(self.vocab),
            "vector_dim": len(self.doc_vectors[0]) if self.doc_vectors else 0,
            "top_k": self.top_k,
            "is_built": self.is_built,
        }

    def show_db_tables(self):
        """打印数据库中所有表的内容"""
        conn = self._get_conn()
        cursor = conn.cursor()

        # documents 表
        print("\n📋 documents 表:")
        print(f"{'ID':<4} {'文件名':<30} {'标题':<25}")
        print("-" * 65)
        cursor.execute("SELECT id, file_name, title FROM documents")
        for row in cursor.fetchall():
            print(f"{row['id']:<4} {row['file_name']:<30} {row['title']:<25}")

        # chunks 表
        print(f"\n📋 chunks 表（前 5 条）:")
        print(f"{'ID':<4} {'document_id':<13} {'chunk_id':<25} {'文本预览':<30}")
        print("-" * 75)
        cursor.execute(
            "SELECT id, document_id, chunk_id, substr(text, 1, 40) AS preview "
            "FROM chunks LIMIT 5"
        )
        for row in cursor.fetchall():
            print(f"{row['id']:<4} {row['document_id']:<13} {row['chunk_id']:<25} {row['preview']:<30}")

        # index_cache 表
        cursor.execute("SELECT key, length(value) AS size FROM index_cache")
        cache_row = cursor.fetchone()
        if cache_row:
            print(f"\n📋 index_cache 表: {cache_row['key']} ({cache_row['size']} 字节)")


# ============================================================
# 演示
# ============================================================
def demo_rag():
    """完整的 RAG 演示"""
    print("=" * 70)
    print("  作业五：本地 RAG（检索增强生成）案例演示")
    print("  📦 知识库存储: SQLite 数据库")
    print("  🔍 检索方式: 本地 TF-IDF + 余弦相似度")
    print(f"  🤖 生成模型: {CHAT_MODEL}")
    print("=" * 70)

    engine = RAGEngine(top_k=3)
    engine.initialize(force_rebuild=False)

    # 打印数据库内容
    print("\n" + "─" * 60)
    print("📋 数据库内容一览")
    print("─" * 60)
    engine.show_db_tables()

    # 统计信息
    st = engine.stats()
    print(f"\n📊 引擎统计:")
    print(f"  文档数: {st['documents']}")
    print(f"  文本块数: {st['chunks']}")
    print(f"  词表大小: {st['vocab_size']}")
    print(f"  向量维度: {st['vector_dim']}")

    # 测试问答
    print("\n" + "─" * 70)
    print("📝 开始 RAG 问答测试")
    print("─" * 70)

    test_questions = [
        "Python 有哪些常用的数据类型？",
        "什么是 Transformer 架构？它为什么重要？",
        "世界最高峰是什么？它有多高？",
        "RAG 的工作原理是什么？它有什么优势？",
        "亚洲最大的国家有哪些？",
    ]

    for i, q in enumerate(test_questions, 1):
        print(f"\n{'='*70}")
        print(f"  测试 {i}/{len(test_questions)}")
        print(f"{'='*70}")
        answer = engine.query(q)
        print(f"\n📝 回答:\n{answer}\n")
        print("─" * 70)

    engine.close()
    print("\n" + "=" * 70)
    print("  ✅ 本地 RAG（SQLite 版）演示完成！")
    print("=" * 70)


def interactive_mode():
    """交互式问答"""
    engine = RAGEngine()
    print("\n正在初始化 RAG 引擎...")
    engine.initialize(force_rebuild=False)

    print("\n" + "=" * 70)
    print("  🎯 交互式 RAG 问答（基于 SQLite 数据库）")
    print("  输入问题开始，输入 'exit' 退出，输入 'reinit' 重建数据库")
    print("=" * 70)

    while True:
        print()
        try:
            question = input("❓ > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break

        if question.lower() in ("exit", "quit", "q", "退出"):
            print("👋 再见！")
            break
        if question.lower() in ("reinit", "重建"):
            engine.close()
            engine = RAGEngine()
            engine.initialize(force_rebuild=True)
            continue
        if not question:
            continue

        try:
            answer = engine.query(question)
            print(f"\n📝 回答:\n{answer}\n")
        except Exception as e:
            print(f"\n❌ 错误: {e}\n")

    engine.close()


# ============================================================
# 主函数
# ============================================================
def main():
    print("作业五：本地 RAG（检索增强生成）— SQLite 数据库版")
    print(f"生成模型: {CHAT_MODEL}")
    print(f"数据库: {DB_PATH}")
    print(f"API Key: {API_KEY[:12]}...{API_KEY[-4:]}")

    try:
        mode = input("\n选择模式 [1=自动演示, 2=交互问答, Enter=自动演示]: ").strip()
        if mode == "2":
            interactive_mode()
            return
    except (EOFError, OSError):
        pass
    demo_rag()

    print("\n" + "=" * 70)
    print("作业五全部完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
