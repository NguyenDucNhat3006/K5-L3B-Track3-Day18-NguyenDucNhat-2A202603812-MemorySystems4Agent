# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Đức Nhật
- MSSV: 2A202603812
- Repo cá nhân trên GitHub. [Memory Systems for AI Agent](https://github.com/NguyenDucNhat3006/K5-L3B-Track3-Day18-NguyenDucNhat-2A202603812-MemorySystems4Agent)
- Môi trường chạy gồm Windows build 26200, PowerShell và Python 3.11.9 trong `.venv`.
- **SHA của mã đã kiểm chứng** `2ec6e6a998c68a0f949466980761910d9396ab9d`.

Chạy từ thư mục gốc của repo.

~~~powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r lab/config/requirements.txt
& $python lab/tools/check_frozen.py
& $python lab/tools/test_lab.py lab/tests/autograder -q
& $python lab/tools/test_lab.py lab/tests/student -q
& $python lab/tools/test_lab.py -q
& $python lab/src/benchmark.py
~~~

## Thiết kế CP1–CP3

- **Bộ nhớ ngắn hạn.** Baseline lưu lịch sử trong RAM theo cặp `user_id` và `thread_id`. Khi hỏi lại, agent đọc lời tự khai trong các tin nhắn của đúng phiên, rồi dùng giá trị mới nhất của mỗi trường. [BaselineAgent](../../lab/src/agent_baseline.py)
- **Hồ sơ lâu dài.** Advanced lưu các dòng Markdown dạng `- trường: giá trị` vào `User.md` riêng cho từng user. ID được mã hóa hex để dấu phân cách đường dẫn và khác biệt hoa/thường trên Windows không làm trùng đường dẫn. Bộ lưu trữ còn kiểm tra đường dẫn đích nằm trong thư mục hồ sơ. Khi nhận lời đính chính, agent thay giá trị theo khóa. Khi đọc lại, hồ sơ được ưu tiên hơn fact cũ trong thread. [UserProfileStore](../../lab/src/memory_store.py), [AdvancedAgent](../../lab/src/agent_advanced.py)
- **Nén ngữ cảnh.** Khi tổng token ước lượng của summary và tin nhắn vượt ngưỡng, agent giữ nguyên các tin nhắn gần nhất. Phần cũ chuyển thành fact và ghi chú ngắn. Fact đã có được mang sang lần nén tiếp theo. Benchmark dùng cấu hình mặc định 600 token và giữ 4 tin nhắn. [CompactMemoryManager](../../lab/src/memory_store.py)

## Hai bảng benchmark CP4

### Standard

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2523 | 11332 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2565 | 16867 | 1.00 | 5.00 | 284 | 0 |

### Long-context Stress

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2575 | 21304 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2642 | 8403 | 1.00 | 5.00 | 307 | 9 |

Benchmark khởi tạo agent và state tạm riêng cho mỗi bộ dữ liệu. Sau mỗi hội thoại, từng câu recall được hỏi ngay trong một thread mới. Các lượt hội thoại và recall đều được tính vào tổng token và số lần compact. Hai lần chạy với state sạch cho cùng kết quả. [Log benchmark](../../lab/results/benchmark.txt), [Mã benchmark](../../lab/src/benchmark.py)

Token được ước lượng bằng số ký tự sau khi bỏ khoảng trắng ở hai đầu, chia 4 và làm tròn lên. **Agent tokens only** cộng tin nhắn user và assistant mỗi lượt. **Prompt tokens processed** cộng các phần ngữ cảnh được xử lý mỗi lượt, gồm câu hiện tại đúng một lần. **Memory growth** là tổng số byte hồ sơ sau trừ trước khi chạy.

Recall chuẩn hóa câu trả lời và fact kỳ vọng bằng Unicode NFC và `casefold()`, rồi kiểm tra chuỗi con. Mỗi câu được 1 điểm nếu đủ fact, 0,5 nếu có một phần và 0 nếu thiếu hết hoặc danh sách kỳ vọng rỗng. **Response quality** là `5 × số fact khớp / tổng số fact kỳ vọng`, lấy trung bình các câu recall. Danh sách kỳ vọng rỗng cho điểm 0.

## Phân tích và test CP5

Ở Standard, Advanced cần thêm 5.535 prompt token so với Baseline. Các thread ngắn không kích hoạt compact, trong khi hồ sơ được đọc thêm mỗi lượt. Ở Stress, Advanced compact 9 lần và giảm prompt từ 21.304 xuống 8.403 token, tương đương 60,6%. Tệp hồ sơ tăng 284 byte ở Standard và 307 byte ở Stress.

Advanced nhớ qua instance mới vì fact được ghi xuống đĩa. Test ngoài dataset cho Mai Chi chuyển từ Tam Kỳ đến Quy Nhơn ở một thread khác. Khi quay lại thread cũ hoặc mở instance mới, câu trả lời chứa Quy Nhơn và không còn Tam Kỳ. Một lỗi phát hiện khi thử CP3 là câu yêu cầu “Nhắc lại giúp mình tên…” không có dấu hỏi có thể bị xem là lời tự khai và ghi đè tên. Bộ trích fact đã bổ sung dấu hiệu nhận diện yêu cầu nhắc lại. CP5 kiểm tra nội dung hồ sơ giữ nguyên sau một câu recall dạng này.

Bốn test CP5 kiểm tra đọc, ghi, sửa và tách hồ sơ giữa hai user, giữ fact qua nhiều lần compact, nhớ qua instance mới sau đính chính, và giảm prompt load trên hội thoại dài trong khi vẫn nhớ tên. Nhóm học viên có 17 test đạt, gồm 4 test CP5, 10 ca hồi quy C3/C6 và 3 test bonus. Autograder có 27 test đạt. Tổng cộng 64 test đạt khi chạy toàn bộ. Checker xác nhận 39 file khóa khớp. [Test CP5](../../lab/tests/student/test_agents.py), [Log autograder](../../lab/results/pytest-core.txt), [Log test học viên](../../lab/results/pytest-student.txt)

Bộ trích fact dựa trên mẫu tiếng Việt nên có thể bỏ sót cách nói khác hoặc lưu nhầm lời đùa và thông tin tạm thời. Summary giới hạn ghi chú cũ nên có thể bỏ mất chi tiết để trả lời câu hỏi sau. Phép so khớp chuỗi vẫn cho điểm nếu câu trả lời chứa cả fact đúng và fact cũ sai. Vì vậy, test đính chính kiểm tra cả giá trị cần có và giá trị phải vắng mặt. Điểm quality phản ánh độ bao phủ fact trên bộ câu hỏi này. Token ước lượng dùng để so sánh hai agent trong lab.

## Bonus và tự đánh giá

### B1 — Ngưỡng tin cậy khi ghi hồ sơ

Lời tự khai xác định được giá trị nhận điểm 0,95. Câu có dấu hiệu dè dặt như “có lẽ” hoặc “hình như” nhận 0,45. Chỉ fact đạt `PROFILE_CONFIDENCE_THRESHOLD` được ghi bền vững. Đây là điểm heuristic từ cách diễn đạt và chưa được hiệu chuẩn xác suất. Trong phép đối chứng, hai agent đều học Tam Kỳ từ câu khẳng định. Sau câu “Có lẽ mình đang sống ở Quy Nhơn”, ngưỡng 0,40 cho phép ghi Quy Nhơn, còn ngưỡng mặc định 0,70 giữ Tam Kỳ khi hỏi ở thread mới. [Test và log bonus](../../lab/results/pytest-bonus.txt)

### B2 — Bộ nhớ hết hạn theo thời gian

`PROFILE_DECAY_DAYS` mặc định bằng 0. Khi đặt số ngày dương, nơi ở và nghề nghiệp hết hạn theo lần tự khai được chấp nhận gần nhất. Lời xác nhận cùng giá trị sẽ làm mới thời điểm. Tên và fact cũ chưa có mốc thời gian vẫn được giữ. Fact quá hạn được lọc lúc đọc, nên tệp gốc vẫn phục vụ đối chiếu. Agent loại fact quá hạn khỏi kết quả offline kể cả khi bản cũ còn trong summary. Ở live, khi có fact quá hạn, lượt đó dùng hồ sơ còn hiệu lực và tin nhắn hiện tại để tránh đưa lại giá trị cũ từ lịch sử.

Test đặt ngưỡng hai ngày và dùng đồng hồ giả. Sang ngày thứ hai, nơi ở đã xác nhận lại và tên vẫn truy xuất được, còn nghề nghiệp chưa xác nhận hết hạn. Agent đối chứng tắt decay vẫn nhớ nghề. Xác nhận nghề thêm một lần làm fact sử dụng được trở lại. Rủi ro của TTL ngắn là một nghề hoặc nơi ở vẫn đúng có thể bị ẩn chỉ vì người dùng chưa nhắc lại. [Test và log bonus](../../lab/results/pytest-bonus.txt)

### B3 — Chế độ live qua cấu hình provider

Hai agent dùng cấu hình model đã cấp khi bật live. Baseline gửi lịch sử đúng thread. Advanced thêm hồ sơ và summary, rồi ghi lại fact và cập nhật lịch sử sau khi lời gọi thành công. Test với model thay thế kiểm tra rằng `force_offline=True` không khởi tạo provider và lỗi lời gọi không tạo lượt trùng khi thử lại. Khi provider trả usage, demo lấy token đầu vào từ đó. Offline và provider thiếu usage dùng estimator của lab. [Test bonus](../../lab/tests/student/test_bonus.py)

Demo dùng tên giả Lina Chen, tạo agent mới khi hỏi lại và tách thư mục state giữa bốn cấu hình. Có thể chạy qua provider đã bật bằng `python lab/src/benchmark.py --live-demo`. Benchmark bắt buộc vẫn chạy offline khi gọi lệnh mặc định.

| Agent | Chế độ | Recall | Prompt token trên hai lượt | Nguồn số token |
|---|---|---:|---:|---|
| Baseline | Offline | 0,00 | 14 | Ước lượng |
| Baseline | Live | 0,00 | 76 | Tokenizer của model qua endpoint |
| Advanced | Offline | 1,00 | 24 | Ước lượng |
| Advanced | Live | 1,00 | 150 | Tokenizer của model qua endpoint |

Trong lượt recall live, Baseline tự giới thiệu là Qwen. Advanced trả lời đúng “Lina Chen” sau khi mở instance mới. Hai cột số liệu offline và live dùng cách đếm khác nhau, nên phần chênh lệch không quy đổi trực tiếp thành chi phí. [Log demo live](../../lab/results/bonus-live.txt)

Để chạy demo CPU trên máy local, tải tệp Qwen2.5-0.5B-Instruct Q4_K_M, rồi chạy từ thư mục gốc. Môi trường này tách khỏi `.venv` của core. [Tệp model Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf), [Hướng dẫn nạp GGUF](https://huggingface.co/docs/transformers/v4.57.0/gguf)

~~~powershell
$liveVenv = Join-Path $env:TEMP "day18-memory-live\venv"
python -m venv $liveVenv
$livePython = Join-Path $liveVenv "Scripts\python.exe"
& $livePython -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
& $livePython -m pip install tabulate==0.9.0 langchain-openai==1.8.5 transformers==4.57.6 gguf==0.19.0 accelerate==1.16.0
& $livePython lab/tests/student/verify_bonus_live.py "C:\models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
~~~

Khi chạy local, chi phí chủ yếu là thời gian CPU và RAM. Nếu dùng provider từ xa, lịch sử và hồ sơ trong prompt được gửi đến dịch vụ. Cần tính chi phí đầu vào và đầu ra theo model dùng thực tế và xem xét dữ liệu nhạy cảm trong hồ sơ. Kết quả một câu recall với dữ liệu giả chỉ kiểm chứng luồng gọi model và đọc bộ nhớ.

### Tự đánh giá

**Phần bắt buộc tự đánh giá 99/100.** [Rubric](../../docs/RUBRIC.md)

| Tiêu chí | Điểm tự đánh giá | Căn cứ |
|---|---:|---|
| C1 | 5/5 | Estimator dùng chung, trả 0 với chuỗi rỗng và số nguyên dương với chuỗi có nội dung. |
| C2 | 10/10 | Hồ sơ đọc lại được, sửa đúng một lần xuất hiện, tách theo user và kiểm tra đường dẫn đích. |
| C3 | 15/15 | Compact giữ nguyên recent messages, mang fact qua nhiều lần nén và giảm prompt load khi chạy Stress. Ca chỉ hỏi–đáp giữ câu hỏi dưới dạng ghi chú, không tạo fact. |
| C4 | 10/10 | Baseline nhớ trong đúng thread, quên ở thread mới và có bộ đếm token hội thoại và token prompt. |
| C5 | 15/15 | Advanced nhớ từ `User.md` qua instance mới và tính cả hồ sơ, summary và recent messages vào prompt. |
| C6 | 9/10 | Các ca đính chính, câu hỏi, đi họp có thời hạn, câu đùa và tách user đều qua kiểm thử. Kiểm tra bổ sung cho thấy câu “Mình ở Đà Lạt để họp với khách hàng” thiếu dấu hiệu thời hạn vẫn có thể ghi đè nơi ở ổn định. |
| C7 | 10/10 | Hai bảng có đủ sáu chỉ số, cùng estimator và công thức recall và quality được ghi rõ. |
| C8 | 10/10 | Cùng thứ tự đầu vào, mỗi câu recall có thread riêng và hai lần benchmark với state sạch cho cùng kết quả. |
| C9 | 5/5 | Bốn test CP5 có assertion theo hành vi, kèm ca hồi quy cho C3 và C6. |
| C10 | 10/10 | Báo cáo có hai bảng, phân tích chi phí ngữ cảnh, giới hạn heuristic và các log để tái hiện. |

**Bonus tự đánh giá 10/10.** B1 và B2 có phép đối chứng, còn B3 có log gọi model thật và so sánh với offline.

## AI, tài liệu tham khảo và khó khăn

Codex hỗ trợ gợi ý, giải thích mã, ghi log và hướng dẫn hoàn thành bài làm. [Checkpoint](../../docs/CHECKPOINTS.md), [Hợp đồng phép đo](../../docs/contracts.md)

### Tự kiểm chứng

Trong ca kiểm thử, Mai Chi đã khai sống ở Tam Kỳ rồi đính chính sang Quy Nhơn ở một thread khác. Khi hỏi lại ở thread cũ và sau khi tạo instance mới, cả hai câu trả lời đều chứa Quy Nhơn và không còn Tam Kỳ. [Test recall qua phiên](../../lab/tests/student/test_agents.py)

`User.md` được ưu tiên khi trả lời về hồ sơ vì nó lưu thông tin mới nhất đã được chấp nhận, kể cả cập nhật từ thread khác. Summary ghi lại ngữ cảnh của thread tại thời điểm nén nên có thể vẫn chứa thông tin trước lần đính chính. Thứ tự ưu tiên này giúp câu trả lời dùng nơi ở hiện tại khi người dùng quay lại một thread cũ.
