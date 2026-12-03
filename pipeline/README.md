# 当前 RAG 流程：使用说明与实验配置

更新日期：2026-12-03。本文依据本仓库 `pipeline/src/vailna_rag/` 源码、原始实验驱动脚本及本机索引 manifest 编写，记录当前实现；不修改已投稿论文，也不重新运行生成实验。

## 1. 先选择运行目标

| 目标 | 入口 | 需要模型/GPU吗 |
|---|---|---|
| 核验已发布论文指标 | 仓库根目录 `src/reproduce_current.py` | 不需要，使用已发布特征与分数 |
| 自己建语料、检索、重排、问答 | `python -m vailna_rag` | 编码/重排服务；生成可选 GGUF 或 NF4 |
| 给已经排好序的上下文批量生成答案 | `python -m vailna_rag.generation` | NF4 需要 CUDA；或调用 llama.cpp |
| 理解原实验的五域配对生成与 FTR 特征采集 | 本文第 12 节的历史脚本 | 需要本地原始资料及路径适配 |

**交互式示例并不等于论文配置。** `ask` 默认使用 GGUF 聊天接口、要求引用证据、最多输出 128 tokens；论文主实验使用 Qwen NF4、普通文本模板、最多 64 tokens。两者模板、量化和输入处理不同，不能把任一 `ask` 输出直接当成已发布论文结果。

## 2. 整体流程

```text
原始文档 → 预处理/去重 → 统计文档长度 P95 → 固定字符窗口切块（部分重叠）
         → BGE-M3 FP16 编码 → L2 归一化 → SQLite + vectors.npy + FAISS

问题 → BGE-M3 编码 → 精确向量检索 top-100
     → BGE-reranker-v2-m3 FP16 对 100 个候选打分
     → 全局排序 → top-5 → 按顺序拼接上下文 → Qwen NF4 → 答案判分

同一问题 → 无上下文 Qwen NF4 直答 → 首 token 相关特征 → FTR 风险评分
                                                    → 决定直答/检索
```

RetrievalQA 是主实验的例外：直接使用发布数据自带的前 5 个片段和原顺序，不使用本地重新检索的片段替换它们。本地 RetrievalQA 索引仅供单独的检索诊断。

当前 CLI 提供普通 RAG 能力，**没有在线集成 FTR 路由命令**。发布的 FTR 评估在已对齐的直答/RAG 结果上执行，详见仓库根目录 README。

## 3. 目录与代码分工

### 3.1 发布仓库

```text
pipeline/
  README.md                 # 本说明
  pyproject.toml            # 安装依赖、命令入口
  src/vailna_rag/
    chunking.py             # 固定/递归/语义切块，保留字符偏移
    client.py               # llama.cpp HTTP、归一化、全局重排
    store.py                # 构建产物、SQLite、FAISS/NumPy 检索
    cli.py                  # build / search / ask
    generation.py           # NF4、提示词、批量断点与判分
    __main__.py             # python -m vailna_rag
scripts/reference/          # 保留本机路径的历史采集脚本
src/                        # 特征级 CPU 复现，不是上述 pipeline/src
```

### 3.2 本机执行目录

- 原始流程工程：`D:\python_project\python\vanilla_rag\vailna-rag`。
- 当前发布工程：`D:\python_project\python\FTR-rag\publish-v28`。
- 数据集：`D:\python_project\datasets`。
- 模型和路径映射：`D:\python_project\modules\models`、`D:\python_project\modules\model_paths.json`。
- 原始流程的 `artification/` 存放语料准备、索引、检索、生成及特征；目录名沿用历史拼写，不是 `artifacts`。

发布代码与本机 `src/vailna_rag/` 七个 Python 文件在本次核对时逐字节一致。发布仓库没有包含原工程的全部驱动脚本、语料、索引和生成文本。

## 4. 模型与服务

| 角色 | 当前实验模型 | 格式/精度 | 接口 |
|---|---|---|---|
| 编码、语义边界 | BGE-M3 | FP16 GGUF | `http://127.0.0.1:8081/v1/embeddings` |
| 重排 | BGE-reranker-v2-m3 | FP16 GGUF | `http://127.0.0.1:8082/reranking` |
| 论文主生成器 | Qwen2.5-7B-Instruct | Transformers 权重，加载为 NF4 | 进程内调用，不经过 8080 |
| 交互式生成器 | Qwen2.5-7B-Instruct | Q4_K_M GGUF | `http://127.0.0.1:8080/v1/chat/completions` |
| 跨模型分析 | Llama-3.1-8B-Instruct | Transformers/NF4 采集脚本 | 独立实验，不是主结果 |

本机仍保留 BGE Q4_K_M 模型，但当前主检索实验使用 FP16，不能把旧量化索引混入。FP16 GGUF 表示以半精度保存，并非 FP32。NF4 与 GGUF Q4_K_M 是不同的量化/运行方式。

### 4.1 安装

从发布仓库根目录执行：

```powershell
python -m pip install -e .\pipeline
python -m vailna_rag --help
python -m vailna_rag.generation --help
```

基础依赖为 Python >=3.10、NumPy >=1.26、requests >=2.31、faiss-cpu >=1.8。NF4 另需与显卡/驱动匹配的 CUDA PyTorch、Transformers、Accelerate、bitsandbytes；源码使用 `dtype=torch.bfloat16`、`sdpa` 和 `output_logits` 等接口，安装后需核验版本兼容性。这里只记录代码要求，不承诺任意版本组合均可运行，也不提供统一 CUDA 安装命令。

### 4.2 启动服务：本机现有脚本

下面脚本属于原流程工程，未随精简发布目录提供。分别在两个终端运行编码和重排；仅使用 GGUF 回答时才需要第三个服务。

```powershell
# 终端一：默认 CPU 编码
pwsh -ExecutionPolicy Bypass -File D:\python_project\python\vanilla_rag\vailna-rag\src\start-llama.ps1 -Role embedding
# 终端二：默认 CPU 重排
pwsh -ExecutionPolicy Bypass -File D:\python_project\python\vanilla_rag\vailna-rag\src\start-llama.ps1 -Role reranking
# 终端三：可选 GGUF 回答
pwsh -ExecutionPolicy Bypass -File D:\python_project\python\vanilla_rag\vailna-rag\src\start-llama.ps1 -Role generation -GpuLayers 99
```

脚本读取 `model_paths.json`，运行 `modules\llama.cpp\llama-server.exe`，默认上下文 8192、单槽、仅绑定本机。编码使用 `--embedding --pooling cls`；重排使用 `--rerank --pooling rank`。`-GpuLayers` 默认 0，可按显存调整。

其他机器可按同样参数启动 llama-server；模型文件路径必须替换为自己的路径。检查 `/v1/models` 能否返回一个模型，编码服务的模型 ID 必须与索引 manifest 一致。该检查只比较服务标识，并不校验权重哈希；实验归档还应记录实际模型文件。

## 5. 输入格式和切块

### 5.1 文档

UTF-8 `.txt` 被当作一个文档；JSONL 每行一个文档：

```json
{"id":"doc-001","title":"Article title","text":"Document body..."}
```

`text` 必须是字符串，ID 优先取 `_id`，其次 `id`，否则取行号；`title` 可省略。ID 在一次构建中必须唯一。原生读取器不直接解析 PDF、HTML、Parquet 或问答原始嵌套字段，需要先整理为上述格式。JSONL 中的空行也需提前清理。

### 5.2 长度和偏移

长度单位全部是 **Python Unicode 字符数**，不是 token、单词或 UTF-8 字节。块保存左闭右开的 `start_char` / `end_char`，正文满足 `source_text[start_char:end_char] == chunk.text`。标题不计入块长度，编码时再加到正文前。

| 方法 | 实现 | 适用说明 |
|---|---|---|
| `fixed` | 长度上限 size，步长 size-overlap，末块可较短 | 当前论文对应本地索引使用此方法 |
| `recursive` | 空行→换行→句末→空白递归寻找边界，再按上限和重叠输出 | 可选能力，未作为当前主索引配置 |
| `semantic` | 句/行分段后编码，相邻余弦低于阈值形成边界；区域过长再切 | 额外消耗编码请求；阈值默认 0.65 |

默认 size=512、overlap=64；要求 size>0 且 0<=overlap<size。空白块不编码。

### 5.3 P95 的精确定义

`build --p95` 对本次输入范围中**非空文档正文**计算：

```python
size = int(np.quantile(lengths, 0.95, method="higher"))
overlap = size // 8
```

它覆盖显式的 `--size` 和 `--overlap`。这意味着约 95% 文档可在一个块长内容纳；不是把所有文档都截成 P95 后丢掉尾部。长文档继续切成多个重叠块。使用 `--limit` 时 P95 只基于受限范围计算，不能把小样本统计当成全量统计。

生成阶段另有每块正文的 P95 截断。构建 P95 与生成截断是两个独立步骤。此处字符定义是本地实现的明确选择，不能据此断言原论文工程的单位和预处理完全相同。

### 5.4 本机已完成索引（读取 manifest 的记录）

| 索引目录 | 输入文档数 | 块数 | P95 字符 | 重叠字符 |
|---|---:|---:|---:|---:|
| `squad-p95` | 20,233 | 21,264 | 1,315 | 164 |
| `hotpot-p95` | 509,315 | 535,840 | 973 | 121 |
| `nq-p95` | 2,681,468 | 2,822,550 | 1,140 | 142 |
| `triviaqa-p95` | 1,164,382 | 1,246,084 | 835 | 104 |
| `retrievalqa-p95` | 46,373 | 49,363 | 1,129 | 141 |

全部为 1024 维、归一化 float32 向量、FAISS flat 索引。NQ 中 507 条空白文档不参与长度统计/编码，因此 P95 的统计文档数为 2,680,961。TriviaQA 先将证据整理为非空自然段再统计；其“文档”是预处理后的段落。RetrievalQA 这一索引不用于替换主生成实验的官方上下文。

## 6. 构建与产物存储

以下命令从发布仓库根目录运行；创建的是新实验目录：

```powershell
python -m vailna_rag build `
  --input D:\python_project\datasets\nq\beir\corpus.jsonl `
  --output .\pipeline\artification\nq-smoke `
  --method fixed --size 512 --overlap 64 `
  --backend flat --batch-size 8 --limit 100
```

全量 P95 示例（需已有整理语料和编码服务）：

```powershell
python -m vailna_rag build `
  --input D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-p95\squad_corpus.jsonl `
  --output .\pipeline\artification\squad-p95-new `
  --method fixed --p95 --backend flat --batch-size 8
```

构建输出已存在时直接拒绝覆盖；更换模型/切块/后端应使用新目录。构建先写 `.building-*` 临时目录，成功后重命名发布；普通异常会清理临时目录，强制结束可能遗留临时文件。**构建没有逐批断点续传，失败后通常重建**，不同于后面的逐题生成检查点。

| 文件 | 内容/用途 |
|---|---|
| `chunks.sqlite` | chunks 表含 vector_id、chunk_id、doc_id、title、start_char、end_char、text；documents 表约束 ID 唯一 |
| `vectors.npy` | 形状 N×D，float32，L2 归一化，支持 mmap |
| `index.faiss` | flat/hnsw 索引；numpy 后端不生成 |
| `manifest.json` | 块参数、维度、文档数、模型标识、源记录哈希、P95 分布、后端参数 |

编码输入为 `title + "\n" + chunk_text`。源记录哈希基于解析/规范化后的文档记录，不是原始文件字节哈希；chunk_id 根据文档 ID、偏移和文本生成。不要单独搬动 SQLite 或替换向量文件，vector_id 对应向量行号。

百万个 1024 维 float32 向量约 4.096 GB，Flat 另存一份向量，SQLite 还保存正文。NQ 的 vectors.npy 数据区约 11.56 GB，Flat 索引另计相近大小；建库/检索需预留 RAM 和磁盘，不能仅按模型大小估计资源。

## 7. top-100、FAISS 与重排

“top-100”是输出候选数量，不是距离算法。文档和问题均 L2 归一化，`q @ d` 为余弦相似度，越大越近；结果同时提供 `cosine_distance = 1 - cosine_similarity`。

| backend | 算法 | 精确性 |
|---|---|---|
| `flat`（当前主配置） | FAISS `IndexFlatIP` 全量内积 | 精确 |
| `numpy` | mmap 分批 16384 向量矩阵乘法，合并 top-k | 精确 |
| `hnsw` | FAISS `IndexHNSWFlat`，M=32、efConstruction=200 | 近似 |

HNSW 查询 efSearch 默认 128，实际不低于 top-k。`--search-backend numpy` 可在现有任意后端产物上进行精确对照；不能把 flat 产物通过一个查询参数变成 hnsw，必须单独建库。FAISS/NumPy 对并列分数的顺序可能不同。

重排将问题和每个 `title + newline + text` 配对，默认每批 16 个请求 `/reranking`；每批取回全部分数，汇总所有候选后统一降序取 top-n，**不是每批截 top-5 后直接拼接**。主生成用 top-5，召回诊断可以保留 top-20。rerank_score 是重排模型相关性分数，不是余弦相似度；二者不能直接加减。

```powershell
python -m vailna_rag search `
  --artifact D:\python_project\python\vanilla_rag\vailna-rag\artification\squad-p95 `
  --query "What is the capital of France?" --top-k 100 --top-n 5
```

输出 query、candidate_count、results；每个结果包含正文、ID、偏移、余弦得分和重排分数。`--skip-rerank` 直接保留向量前 top-n。候选不足时最多返回实际块数。

`search` 的单次 JSON 输出与批量生成 JSONL **并非同一 schema**：批量输入需要补上 question_id/question，并将 `results` 改存为 `contexts`。CLI 没有内置全数据集批量检索命令；原项目由专门驱动脚本执行。

## 8. 交互式回答

```powershell
# GGUF：需要第三个生成服务
python -m vailna_rag ask `
  --artifact D:\python_project\python\vanilla_rag\vailna-rag\artification\squad-p95 `
  --query "What is the capital of France?" `
  --top-k 100 --top-n 5 --p95-context --context-chars 12000 --max-tokens 64

# NF4：进程内加载模型，不依赖 8080
python -m vailna_rag ask `
  --artifact D:\python_project\python\vanilla_rag\vailna-rag\artification\squad-p95 `
  --query "What is the capital of France?" `
  --generator nf4 `
  --model D:\python_project\modules\models\generation\transformers\Qwen2.5-7B-Instruct `
  --top-k 100 --top-n 5 --p95-context --max-tokens 64
```

`--context-chars` 限制实际拼入的**正文总字符数**，默认 12000，不计标题和模板。`--p95-context` 再限制每个正文不超过 manifest 的 P95，未使用 P95 构建的产物不支持此选项。输出的 `contexts_used` 记录实际使用的正文，原 `results` 仍可保留完整选中块。

GGUF 使用系统提示 `Answer concisely using the supplied evidence. Cite evidence numbers.`、用户 `Evidence:` 和 `Question:`，temperature=0。NF4 的模板见下一节。GGUF 服务自行处理 token 上限；CLI 没有为它实现与 NF4 相同的左侧截断或 token 统计。

## 9. 批量直答/RAG 生成：推荐的可追溯入口

### 9.1 JSONL 输入

```json
{"question_id":"q-001","question":"What is the capital of France?","contexts":[{"title":"France","text":"Paris is the capital of France.","doc_id":"doc-001"}],"answers":["Paris"],"yes_no":false}
```

每行一个问题，question_id 全文件唯一，contexts 必须是**已经选好且排好序**的检索片段。程序不在此阶段重新检索或重排。RAG 模式缺上下文会报错；direct 模式忽略上下文。

### 9.2 配对生成命令

```powershell
python -m vailna_rag.generation `
  --input .\pipeline\artification\reranked_questions.jsonl `
  --output .\pipeline\artification\squad-rag.jsonl `
  --backend nf4 --mode rag --p95 1315 --top-n 5 `
  --max-input-tokens 4096 --max-tokens 64 `
  --model D:\python_project\modules\models\generation\transformers\Qwen2.5-7B-Instruct

python -m vailna_rag.generation `
  --input .\pipeline\artification\reranked_questions.jsonl `
  --output .\pipeline\artification\squad-direct.jsonl `
  --backend nf4 --mode direct --p95 1315 --top-n 5 `
  --max-input-tokens 4096 --max-tokens 64 `
  --model D:\python_project\modules\models\generation\transformers\Qwen2.5-7B-Instruct
```

输入文件需事先生成；上述示例不包含该文件。`--p95` 必填，使用各域对应值；direct 模式虽不使用上下文，参数仍为必填。不同实验用不同输出路径。

### 9.3 论文对应 NF4 设置与完整模板

权重仅从本地加载，CUDA:0，NF4 + double quantization，BF16 计算，SDPA，eval 模式，greedy（do_sample=False），use_cache=True。默认不启用 chat template，最多输入 4096、生成 64 tokens；解码只取新生成部分并去除特殊 token。

直答模板（换行需保持）：

```text
Please use your own knowledge to answer the questions. Only include the answer in your response and try to be concise.

Question: {question}
Answer:
```

RAG 模板：

```text
Please use the provided context to answer the question. Only include the answer in your response and try to be concise.

Context: [1] {title_1}
{text_1}

[2] {title_2}
{text_2}

Question: {question}
Answer:
```

上下文按选定顺序编号到实际数量，一般为 5。NF4 tokenizer 设置左侧截断以优先保留末尾问题；超长时可能截掉最前面的 instruction/片段，不能只写“完整 top-5 一定进入模型”。输出记录实际 token 数和截断标志。

`--chat-template` 会改变输入；`--supplement-knowledge` 允许上下文不足时用参数知识补充，仅支持 NF4 RAG。两者都是额外变体，**当前主结果没有启用**。HotpotQA 主结果为 context-only 的 61.00% 版本，不是知识补足后的 64.69% 版本。

### 9.4 输出和续跑

- `*.jsonl.sqlite`：每完成一题提交一次；以 question_id 为主键。
- `*.jsonl`：全部完成后从 SQLite 导出，经临时文件替换。
- `*.jsonl.summary.json`：配置、题数、可判分题数和准确率。
- 单题保存 prediction、contexts、backend、mode、seconds；NF4 另有 n_prompt_tok、n_ans_tok、input_truncated、original_prompt_tokens；提供答案时保存 answers/correct。

输入 SHA256 和参数进入检查点配置；同一命令重跑跳过已完成题，参数或输入改变会拒绝混用。运行尚未结束时不能仅凭 JSONL 是否出现判断进度，应检查 SQLite/日志。检查点没有记录模型权重哈希或全部软件版本，严谨归档时需另外保存。

## 10. 判分与召回口径

### 10.1 生成正确率

`generation.correctness()`：小写、删除 ASCII 标点、去除英文 a/an/the、合并空白，然后检查任一归一化标准答案是否为预测的子串；HotpotQA yes/no 可使用单词边界。**不是严格字符串相等，也不是语义评审或官方 EM/F1。** 长续写中包含答案也可能得分，错误的否定句也不一定被识别。

NQ 使用已对齐的短答案列表；TriviaQA 使用答案与别名；HotpotQA 使用 answer；SQuAD 使用答案文本。通用批量入口中 `answers: []` 记 0、缺少 answers 字段不判分；**不能传入 null**。历史五域驱动则把未能可靠关联/没有答案目标的样本记为 None 并排除分母，与通用入口不同。复用历史数据时必须显式定义排除规则，不能直接改成空列表后比较准确率。

### 10.2 检索召回

原 `evaluate_p95_recall.py` 用每题命中的相关文档数/相关文档总数，再对题目求均值，分别报告向量检索与重排 @5/@10/@20。SQuAD/NQ 按 doc_id，HotpotQA 按支撑标题匹配。此值不同于答案正确率，也不同于“所有支撑句全部出现”的覆盖率。

TriviaQA/旧 RetrievalQA 诊断使用答案子串构造弱标签，零正例题应单独报告覆盖率。TriviaQA “任一相关块命中即成功”的 Hit@k，与上述宏平均文档 Recall@k 是不同指标，不能互换标题或直接混比；历史脚本不会自动切换为该 Hit@k 定义。RetrievalQA 官方上下文模式也不应被误称为本地重排召回实验。

## 11. 当前论文对应题集与结果

以下读取发布的当前缓存；不是把全量公共验证集全部用于生成，也不是早期单题生成 summary 的直接复制：

| 域 | 当前判分题数 | 当前直答准确率 | 当前始终检索准确率 | 上下文来源 |
|---|---:|---:|---:|---|
| RetrievalQA | 2,468 | 48.70% | 64.71% | 归档混合发布的官方前 5 段，原顺序 |
| NQ | 2,255 | 28.47% | 68.51% | 本地精确 top-100 → FP16 重排 top-5 |
| SQuAD v2 | 1,292 | 20.28% | 81.27% | 同上；原 1,300 条有 8 条关联冲突排除 |
| HotpotQA | 1,300 | 28.00% | 61.00% | 同上；context-only |
| TriviaQA Clean | 1,144 | 62.06% | 89.77% | 段落语料检索、重排 |

共 8,459 条。RetrievalQA 这里是归档混合发布中的 PopQA/TriviaQA 部分，不是原始 1,271 条评价集；HotpotQA 的另一次 7,405 题全验证集检索实验也不是本表题集。

当前直答标签来自与特征**同一次批量生成**的对齐结果。早期 `paper-qwen/summary.json` 的单题直答准确率略有不同，因此不能跨文件任意拼接标签。当前权威指标入口是仓库根目录 `src/reproduce_current.py` 和 `results/reference/new_experiment_summary.json`。

## 12. 历史脚本、FTR 特征与文件衔接

本机原流程 `src/` 中的驱动文件（不是发布 CLI 子命令）：

| 文件 | 工作 |
|---|---|
| `run_p95_builds.py` | 准备/构建 SQuAD、HotpotQA、NQ P95 索引 |
| `prepare_remaining_recall.py` | 整理 TriviaQA 自然段及弱标签、RetrievalQA 诊断数据 |
| `evaluate_p95_recall.py` | top-100 缓存、FP16 重排 top-20、召回统计 |
| `complete_remaining_recall.py` | 接续另外两域构建/诊断，带等待条件 |
| `run_paper_qwen.py` | 从既有排名取 top-5，官方 RetrievalQA 上下文，五域直答/RAG 配对生成 |

本机 `artification/` 的衔接：

```text
paper-p95/、*-p95-preparation/   → 预处理语料、长度统计
*-p95/                         → SQLite/向量/索引/manifest
paper-alignment/               → 题目、原数据关联、答案
p95-recall/<domain>/            → candidates.npz、results.sqlite、per_question.jsonl
p95-recall/retrievalqa/official_contexts.jsonl → 官方片段
paper-qwen/inputs.json          → 按域组织的题目+答案+最终上下文
paper-qwen/checkpoint.sqlite    → 历史配对生成检查点
paper-qwen/*_answers.jsonl      → direct/rag 逐题结果
paper-qwen/aligned-qwen/        → 同次批量生成的特征及核验
```

发布的 `scripts/reference/collect_qwen_aligned.py` 读取 `inputs.json` 和历史配置，核对每题 top-5，再采集 batch=16 的直答输出、首步 logits/熵及 L18 隐状态。其 pre-hook 位于零基 block 18 的输入，对应 hidden_states[18]；分别记录 prefill 最后位置与首个生成 token 回馈时的状态，不应混称为同一个特征。首 token 为 EOS 等情况可能没有有效回馈状态，必须使用有效性标记过滤。

原采集/评估脚本保留工作站路径，有些相对数据路径按原始所在目录设计；移动到 `scripts/reference` 后不能原封不动当成一键命令。模型、原始数据、索引、完整词表 logits 没有随仓库发布。CPU 发布保留紧凑特征、分数和题目，能够重算路由分析，不等于重新执行编码/生成。

## 13. 常见问题与操作检查

| 现象 | 核对方式 |
|---|---|
| 连接失败/HTTP 超时 | 对应角色服务、端口、模型是否启动；客户端默认超时 180s，连接错误/超时最多 3 次尝试 |
| `/reranking` 不存在或缺 relevance_score | 核验 llama-server 是否以 rerank/rank 启动且支持该接口；代码不会自动转换其他接口 |
| Embedding model identity differs | 使用与建库相同的模型服务标识；不要为绕过检查随意改 manifest |
| 内存/磁盘不足 | 检查 vectors.npy、Flat 副本、SQLite、构建临时 vectors.raw 的空间；可先 limit 小样本 |
| 改模型/模板后仍显示已完成 | 原检查点与配置绑定，使用新输出路径，不覆盖旧实验 |
| answers=null 导致失败 | 通用入口需要列表或省略字段；未判分样本需自行明确过滤规则 |
| top-5 召回较高但回答不准 | 检查证据是否完整、是否被截断、模板和答案匹配；单文档命中不保证多跳链完整 |
| 指标和论文稍有不同 | 先核对题 ID、当前同次生成标签、官方/本地上下文、模型精度、模板、解码、排除分母 |

最小运行核验顺序：读取两项命令 `--help` → 服务 `/v1/models` → 小语料 build → search 查看块来源与排序 → NF4/GGUF 分别单题回答 → 两三题 batch direct/rag → 检查输出和断点 → 再运行全量。代码改动后的核验记录应与历史完整实验报告分开保存。

需要检查已发布数值时，从仓库根目录运行 `python src/reproduce_current.py`；TARG-k20 与 SKR 的恢复文件范围见 `docs/SUPPLEMENTARY.md`。本说明只新增文档，没有宣称重新跑完上述 GPU 流程。
