# GraphRAG Benchmark Project
- Họ Tên: Đồng Văn Thịnh
- MSV: 2A202600365
- Track: 3

Dự án này so sánh 3 hướng truy vấn:

- `Flat RAG`
- `Graph RAG`
- `Hybrid RAG`

Mục tiêu là đánh giá mức độ chính xác, chi phí token và thời gian trả lời khi hệ thống làm việc trên tập câu hỏi benchmark về các thực thể công nghệ như OpenAI, Microsoft, Nvidia, Elon Musk, SpaceX và Tesla.

## Deliverables

Theo yêu cầu nộp bài, repo này cung cấp các đầu ra sau:

1. Mã nguồn Python chính:
   - `main.py`
   - `main_v2.py`
   - `rag_engines.py`
   - `database.py`
   - `graph_optimizer.py`
2. Ảnh chụp màn hình đồ thị tri thức:
   - `provider.png`
3. Bảng so sánh kết quả 20 câu hỏi benchmark giữa Flat RAG và GraphRAG:
   - `benchmark_results.md`
4. Phân tích ngắn gọn về chi phí:
   - `cost_analysis.md`

## Cấu Trúc Dự Án

- `main.py`: nạp dữ liệu, tạo triples, và chạy benchmark.
- `rag_engines.py`: cài đặt `FlatRAG`, `GraphRAG`, `HybridRAG`.
- `database.py`: lớp làm việc với Neo4j và ChromaDB.
- `graph_optimizer.py`: phân cụm cộng đồng và sinh tóm tắt cộng đồng.
- `benchmark_results.md`: bảng kết quả 20 câu hỏi.
- `cost_analysis.md`: ghi nhận chi phí token và thời gian trung bình.
- `provider.png`: ảnh chụp đồ thị tri thức đã xây dựng.

## Cách Chạy

### 1. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường

Tạo file `.env` với các biến cần thiết cho OpenAI và Neo4j, ví dụ:

```env
OPENAI_API_KEY=your_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

### 3. Nạp dữ liệu

```bash
python main.py --refresh
```

Lệnh này sẽ lấy dữ liệu Wikipedia, trích xuất triples và lưu vào vector store và knowledge graph.

### 4. Chạy benchmark

```bash
python main.py --benchmark
```

Kết quả benchmark sẽ được xuất ra `benchmark_results.md`.

### 5. Tối ưu đồ thị cộng đồng

```bash
python graph_optimizer.py
```

Lệnh này dùng Louvain clustering để gán community và tạo tóm tắt cộng đồng.

## Tóm Tắt Kết Quả Benchmark

Bảng 20 câu hỏi cho thấy:

- Graph RAG hoạt động tốt với câu hỏi đơn thực thể hoặc quan hệ trực tiếp.
- Graph RAG yếu hơn ở các câu hỏi cần suy luận nhiều bước hoặc thông tin nằm ở nhiều cụm khác nhau.
- Hybrid RAG là cấu hình ổn định nhất vì kết hợp được ưu điểm của vector search và knowledge graph.

## Tóm Tắt Chi Phí

Số liệu hiện tại trong `cost_analysis.md`:

- Tổng token sử dụng của Flat RAG: `29133`
- Tổng token sử dụng của Graph RAG: `12636`
- Thời gian trung bình mỗi câu của Flat RAG: `2.17s`
- Thời gian trung bình mỗi câu của Graph RAG: `1.45s`

Kết luận ngắn:

- Graph RAG tiết kiệm token và nhanh hơn Flat RAG.
- Flat RAG vẫn hữu ích để lấp khoảng trống khi đồ thị chưa phủ đủ.
- Hybrid RAG là lựa chọn cân bằng nhất trong giai đoạn hiện tại.

## Ghi Chú Về Ảnh Đồ Thị

Ảnh `provider.png` có thể dùng làm minh họa cho phần đồ thị tri thức trong báo cáo nộp bài. Nếu cần, bạn có thể thay bằng ảnh chụp từ Neo4j Browser hoặc Matplotlib theo đúng định dạng yêu cầu của giảng viên.

## File Nộp Bài

Nếu cần gói gọn theo đúng deliverables, bạn nên nộp:

- Mã nguồn: `main.py`, `rag_engines.py`, `database.py`, `graph_optimizer.py`
- Ảnh đồ thị: `provider.png`
- Bảng benchmark: `benchmark_results.md`
- Phân tích chi phí: `cost_analysis.md`

