# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Quang Duy
- MSSV: 2A202603462 · Lớp L3A
- Repo: `K5-L34-Track3-DAY18-NguyenQuangDuy-2A202603462-MemorySystems4Agent` — commit code đã chạy: `[điền hash sau khi commit]`
- Môi trường sinh log trong `lab/results/`: Linux, Python 3.13.18, pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0 (đúng `lab/config/requirements.txt`). Code chỉ dùng thư viện chuẩn nên chạy giống nhau trên Windows; `User.md` được đọc/ghi theo byte UTF-8 để Windows không tự đổi `\n` thành `\r\n`.
- Lệnh (từ root, đã kích hoạt `.venv`):

```bash
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                 # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q   # 27 passed
python lab/tools/test_lab.py lab/tests/student -q      # 7 passed
python lab/tools/test_lab.py -q                        # 54 passed
python lab/src/benchmark.py                            # 2 bảng
python lab/src/benchmark.py --ablation                 # + bảng đối chứng compact
```

## Thiết kế CP1–CP3

**Ba lớp memory, ba chỗ lưu khác nhau.**

| Lớp | Ở đâu | Sống bao lâu | Dùng để làm gì |
|---|---|---|---|
| Short-term (recent) | `CompactMemoryManager.state[key]["messages"]` | trong một thread | ngữ cảnh follow-up gần nhất, giữ nguyên văn `keep_messages` message cuối |
| Compact summary | `state[key]["summary"]` | trong một thread | thay phần lịch sử cũ bằng bản tóm tắt có giới hạn độ dài |
| Persistent profile | `<state_dir>/profiles/<user>/User.md` | qua thread và qua instance mới | fact ổn định của từng user |

**Estimator** (`estimate_tokens`): chuẩn hoá NFC + gộp khoảng trắng, rỗng → 0, còn lại `ceil(len/4)` (tối thiểu 1). Cả Baseline, Advanced và benchmark import cùng một hàm nên hai agent đếm giống nhau.

**`UserProfileStore`**: ID chỉ gồm `[A-Za-z0-9_-]` dùng nguyên văn; ID khác được slug hoá và gắn 10 ký tự sha1 của ID gốc (`a/b` → `a_b-<hash>`, khác với `a_b`), sau đó kiểm tra `resolve().is_relative_to(root)`. Vì vậy `../../outside`, `..\outside`, `C:/outside` đều nằm trong `profiles/`, và hai user hợp lệ không bao giờ chung file. `read_text` trả `""` khi chưa có file; `edit_text` thay đúng lần đầu và trả `False` khi không tìm thấy. Thêm `facts()` (parse) và `upsert_facts()`: field đã có thì sửa đúng dòng bằng `edit_text`, field mới thì thêm dòng cuối, nên phần text tự do trong file được giữ nguyên.

Định dạng `User.md` (đúng hồ sơ cuối của suite Standard):

```markdown
# User.md

## Stable facts
- Tên: DũngCT
- Nơi ở hiện tại: Huế
- Nghề nghiệp hiện tại: MLOps engineer
- Mối quan tâm kỹ thuật: ...
- Đồ uống yêu thích: cà phê sữa đá
- Style trả lời mong muốn: ...
- Món ăn yêu thích: mì Quảng
- Thú cưng: corgi tên Bơ
```

**Extraction** (`extract_profile_updates`): tách câu bằng `vi_text.split_sentences`, rồi bỏ câu hỏi. Câu hỏi được nhận ra bằng dấu `?`, hoặc "là gì", "gì" ở cuối câu, "con gì", "ở đâu", "là ai", "thế nào", "phải không", "nhắc lại giúp". Các field được xử lý như sau:

- *Field đơn* (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng): giá trị mới ghi đè giá trị cũ, nên correction được xử lý tự nhiên.
- *Field danh sách* (style, interests): cộng dồn, bỏ trùng. Một mục được nhắc lại thì đưa về cuối, và chỉ giữ tối đa 12 mục mới nhất.
- *Nơi ở*: tách câu thành mệnh đề theo `, ; :`, "chứ", "nhưng", "dù". Mệnh đề có dấu hiệu phủ định, quá khứ, giả định hoặc nhiễu thì bị bỏ ("không còn", "lúc đầu", "trước đó", "chỉ là", "đi họp", "công tác", "đùa", "nếu", "đừng", "cũ"). Địa danh chỉ được coi là nơi ở khi đứng ngay sau "ở", "tại", "sang", "chuyển đến" hoặc "nơi ở (hiện tại) là". Nhờ vậy "Hà Nội chỉ là nơi đi họp" và "nhắc lại Đà Nẵng như ví dụ cũ" không ghi đè nơi ở.
- *Nghề*: cụm `(≤2 từ ASCII) + engineer/developer/manager/scientist/...` (thêm vài nghề tiếng Việt), và phải đứng sau "làm", "là", "sang", "nghề". Câu đùa "hay là chuyển sang product manager… chỉ là câu đùa" bị loại theo cùng luật mệnh đề.

**`CompactMemoryManager`**: compact được kích hoạt khi `tokens(summary) + Σ tokens(messages) > threshold_tokens` và thread còn nhiều hơn `keep_messages` message. Khi compact, `keep_messages` message cuối được giữ nguyên văn, phần cũ được chuyển thành ba phần có cấu trúc, rồi **gộp với summary trước** (fact cũ được giữ, fact mới ghi đè):

- `Facts`: dùng cùng extractor với `User.md`.
- `Topics`: tối đa 10 cụm viết hoa hoặc có số, ví dụ Artemis III, X-59, WMO.
- `Earlier`: tối đa 6 đoạn trích ≤60 ký tự.

Counter `compactions` chỉ tăng khi thực sự có message cũ bị nén. Ở stress test, sau 12 lần compact summary chỉ còn khoảng 178 token, nhưng vẫn giữ `Tên=DũngCT Stress; Nơi ở hiện tại=Đà Nẵng; Nghề=MLOps engineer`.

**Baseline** (`agent_baseline.py`): lịch sử được giữ theo `thread_id`. Khi gặp câu hỏi recall, agent chạy cùng extractor nhưng *chỉ trên các message của chính thread đó*: cùng thread thì nhớ, thread mới thì trả "chưa biết". Baseline không tạo `User.md`. Prompt của mỗi lượt gồm system và toàn bộ lịch sử thread (message hiện tại được tính đúng một lần).

**Advanced** (`agent_advanced.py`) chạy theo thứ tự extraction → `upsert_facts` → append user → đo prompt → sinh response → append assistant → cộng counter. Prompt gồm system, toàn văn `User.md`, summary và recent (đã chứa message hiện tại). Khoá compact memory là `user_id + thread_id`, nên hai user dùng trùng tên thread không thấy lịch sử của nhau; counter công khai vẫn theo `thread_id` đúng interface. Response recall chỉ đọc **giá trị hiện hành** trong `User.md` cho các field được hỏi, nên không liệt kê fact cũ đã bị đính chính. Agent không đọc `expected_contains`.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (lần 1) và `benchmark-run2.txt` (lần 2). Hai file **giống hệt nhau từng byte**: mỗi agent của mỗi suite chạy trong một `TemporaryDirectory` riêng, tạo qua `dataclasses.replace(config, state_dir=...)`, nên lần chạy sau luôn bắt đầu với state sạch. Config: threshold 600, keep 4.

**Standard** — 10 conversation, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3126 | 15526 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2903 | 27546 | 1.000 | 5.00 | 527 | 0 |

**Long-Context Stress** — 1 conversation, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2671 | 22141 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2730 | 9218 | 1.000 | 5.00 | 324 | 12 |

**Phạm vi đo.**

- *Agent tokens only*: Σ(estimate(user) + estimate(response)) của mọi lượt, gồm cả lượt recall.
- *Prompt tokens processed*: Σ context thực dùng ở từng lượt (system + profile + summary + recent/lịch sử; message hiện tại tính một lần).
- *Compactions*: tổng trên mọi training thread và recall thread.
- *Memory growth*: Σ kích thước `User.md` của mọi user trong suite, sau trừ trước; Baseline = 0.

**Recall.** Chuẩn hoá NFC + `casefold()`. Có đủ mọi chuỗi kỳ vọng → 1, có một phần → 0.5, không có hoặc expected rỗng → 0. Lấy trung bình trên các câu recall. Mỗi câu recall được hỏi ngay sau conversation của nó, trong một thread mới riêng.

**Quality (0–5, heuristic, không phải đánh giá ngữ nghĩa của model thật)** = `3 × recall_points` + 1 nếu câu trả lời không rỗng và không chứa "chưa biết/không biết/chưa có thông tin" + 1 nếu câu trả lời ≤ 80 token (dataset yêu cầu style ngắn gọn). Câu trả lời rỗng được 0. Giới hạn: điểm này thưởng việc chứa đúng chuỗi, chứ không kiểm tra câu văn tự nhiên hay giọng điệu có đúng style người dùng muốn không. Baseline được 1.00 là vì câu "chưa biết…" của nó ngắn.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline được 0/14 và 0/3 vì mọi câu recall nằm ở thread mới. Đây là hành vi đúng của đối chứng: nó vẫn trả lời được tên trong cùng thread (test cp2). Advanced đọc `User.md` từ đĩa, nên một `AdvancedAgent` mới tạo trên cùng `state_dir` vẫn trả lời đúng (test cp3 và `test_cross_session_recall`). Các correction đều được xử lý đúng:

- Đà Nẵng → Huế (conv-03)
- backend → MLOps (conv-06)
- Huế → Đà Nẵng (stress)
- Nhiễu bị bỏ qua: Hà Nội (nơi đi họp), product manager (câu đùa), Đà Nẵng ở conv-10 ("như ví dụ cũ")

Câu trả lời chỉ chứa giá trị mới, ví dụ stress Q2 → `Nơi ở hiện tại: Đà Nẵng; Nghề nghiệp hiện tại: MLOps engineer.`

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 27 546 so với 15 526, +77%).** Mỗi conversation chỉ khoảng 10 lượt ngắn (≈300–400 token), không chạm ngưỡng 600, nên compact không xảy ra lần nào. Trong khi đó Advanced trả thêm hai khoản cố định ở mọi lượt:

- Toàn văn `User.md`: 10 951 token cộng dồn qua 115 lượt.
- System prompt dài hơn: 3 795 so với 2 070.

Phần lịch sử thực chất của hai bên gần như bằng nhau (≈12 800 so với ≈13 456). Đổi lại, recall tăng từ 0 lên 1.0. *Agent tokens only* của Advanced thấp hơn một chút (2 903 so với 3 126) chỉ vì câu "Đã ghi nhận." ngắn hơn câu xác nhận của Baseline. Đây là token hội thoại, không phải chi phí xử lý.

**Compact ở thread dài (Stress: 9 218 so với 22 141, −58%).** Baseline phải xử lý lại toàn bộ lịch sử ở mỗi lượt, nên prompt tăng gần bậc hai theo số lượt. Advanced compact 12 lần, nên prompt mỗi lượt dao động trong khoảng 450–660 token (sau lượt đầu) thay vì tăng dần. Bảng đối chứng chỉ đổi ngưỡng compact của Advanced (`lab/results/compact-ablation.txt`) tách riêng tác dụng của compact:

| Stress, Advanced | Prompt tokens | Compactions | Recall |
|---|---:|---:|---:|
| no-compact | 24 257 | 0 | 1.000 |
| threshold 600 (mặc định) | 9 218 | 12 | 1.000 |
| threshold 300 | 8 835 | 28 | 1.000 |

Không compact thì Advanced còn tốn hơn Baseline (24 257 so với 22 141, vì phải mang thêm profile). Compact là thứ tạo ra mức giảm 62%. Hạ ngưỡng xuống 300 chỉ giảm thêm 4%, vì summary và profile có kích thước sàn. Recall vẫn giữ 1.0 vì fact nằm ở `User.md`, không phụ thuộc vào summary.

**Memory growth.** Standard tăng 527 byte cho 8 field, stress tăng 324 byte. Hai field danh sách là nơi phình to (interests đã có 9 mục, có cả mục kém giá trị như "markdown"), nên mới đặt giới hạn 12 mục. Chi phí này là thật: mỗi byte profile bị cộng lại ở *mọi* lượt (xem con số 10 951 token ở trên).

**Rủi ro và giới hạn.**

1. Extractor dựa trên luật: chỉ biết các địa danh trong `KNOWN_LOCATIONS` và một số mẫu câu. Một cách nói khác (ví dụ "dọn về quê ở Bến Tre") có thể bị bỏ sót.
2. Một luật sai có thể ghi một fact sai *bền vững* vào `User.md`. Từ đó, mọi thread sau đều trả lời sai một cách tự tin. Đây là rủi ro lớn hơn so với việc quên.
3. Style được cộng dồn nên không xử lý được khi người dùng đổi hẳn style (từ "chi tiết" sang "ngắn gọn" thì cả hai cùng nằm trong hồ sơ).
4. Phần `Earlier` của summary chỉ giữ 6 đoạn trích 60 ký tự. Nội dung tin tức trong stress test chỉ còn lại ở mức Topics (Artemis III, X-59, WMO, British Columbia), không còn pattern "readiness/externality/uncertainty/efficiency" mà người dùng muốn giữ.
5. Recall kiểu so chuỗi không phạt việc liệt kê thừa. Vì vậy câu trả lời của mình chỉ in field được hỏi, và các test correction kiểm tra cả chuỗi *không được* xuất hiện.
6. Token chỉ là ước lượng `chars/4`, không phải hoá đơn API.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`, 7 passed). Mỗi test dùng `make_config(tmp_path)` với threshold 80 và keep 2. Dữ liệu là tên/địa danh ngoài dataset (Phương Thảo, Hải Phòng → Bắc Ninh, Seoul, Gia Huy, Bảo Châu, Cần Thơ):

1. `test_user_markdown_read_write_edit`: kiểm tra CRUD; edit chỉ thay lần đầu; edit với chuỗi không có thì trả False; correction bằng upsert không tạo dòng trùng; `a/b` ≠ `a_b`; path traversal bị chặn.
2. `test_compact_trigger`: chưa vượt ngưỡng thì chưa compact. Sau 12 message dài: ≥2 lần compact, recent giữ đúng nguyên văn và thứ tự, dòng `Facts:` của summary vẫn chứa tên/nơi ở từ message đầu tiên, summary ngắn hơn phần bị thay, thread khác độc lập.
3. `test_cross_session_recall`: Baseline nhớ trong thread nhưng quên ở thread mới. Advanced sau khi restart instance trả lời đúng Bắc Ninh và data scientist, không nhắc Hải Phòng hay Seoul. Một user khác không thấy hồ sơ này.
4. `test_compact_reduces_prompt_load_on_long_thread`: thread 31 lượt. Prompt của Advanced < 1/3 Baseline; prompt mỗi lượt ở cuối thread không vượt 1.5 lần đầu thread; vẫn trả lời đúng tên nói ở lượt đầu.

Ngoài ra có ba ca bổ sung: câu yêu cầu nhắc lại không có dấu `?`; correction nghề kèm câu đùa; kiểm tra counter Baseline cộng đủ mọi lượt.

Để chắc các test bắt được lỗi thật, mình cố ý làm hỏng code rồi chạy lại. Bỏ phần gộp fact cũ khi compact (`merged_facts = facts`) → test 2 fail. Tắt luật mệnh đề phủ định → test 3 fail. Lần đầu thử, test 2 *không* fail, vì tên vẫn còn trong `Earlier`/`Topics`. Mình đã tăng lên 12 message và assert riêng trên dòng `Facts:`.

**Một lỗi đã tìm được.** Lần chạy benchmark đầu cho recall Standard = 0.964. Câu recall "Nhắc lại giúp mình: tên, món ăn yêu thích và mình nuôi con gì." kết thúc bằng dấu chấm nên không bị coi là câu hỏi. Mẫu `nuôi …` bắt được chữ "gì", và `User.md` bị ghi đè thành `Thú cưng: gì`. Đây đúng là lỗi "lưu câu hỏi thành fact" mà đề cảnh báo. Cách sửa:

- Nhận diện thêm "gì" ở cuối câu, "con gì", "nhắc lại giúp".
- Thêm lưới an toàn `_cut_value` từ chối giá trị là từ để hỏi.
- Thêm test `test_extraction_rejects_questions_and_interrogative_values`.

Sau khi sửa, recall = 1.000 và hồ sơ giữ `corgi tên Bơ`.

## Bonus và tự đánh giá

Không thực hiện bonus. B1 (confidence threshold), B2 (decay) và B3 (live mode) đều chưa làm; `_maybe_build_langchain_agent` ném `NotImplementedError` có ghi chú rõ. Bonus: 0/10.

| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | estimator dùng chung, test cp1 |
| C2 | 10/10 | CRUD, isolation, path containment |
| C3 | 15/15 | trigger, recent, summary kế thừa, prompt-load |
| C4 | 10/10 | test cp2 |
| C5 | 15/15 | restart instance, prompt gồm profile + summary + recent |
| C6 | 10/10 | correction, nhiễu, tách user |
| C7 | 9/10 | đủ 6 chỉ số; quality là heuristic khá thô |
| C8 | 10/10 | test spy, hai lần chạy giống hệt |
| C9 | 5/5 | 4 test + 3 ca thêm, đã thử làm hỏng code để kiểm tra |
| C10 | 9/10 | đủ mục; log sinh trên Linux, nên chạy lại trên máy cá nhân trước khi nộp |
| **Tổng** | **98/100** | Bonus 0/10 |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude (Anthropic, model Claude Opus 5.5) hỗ trợ viết code CP1–CP4, các test cá nhân, chạy kiểm thử/benchmark để sinh log và soạn nháp báo cáo này. Kết quả trong báo cáo được lấy trực tiếp từ log chạy thật trong `lab/results/`. `[Tự điền: phần bạn đã tự đọc lại, tự chạy lại trên máy mình, và quyết định thiết kế bạn tự giải thích được.]`
- **Tài liệu:** đề bài trong repo (`docs/contracts.md`, `CHECKPOINTS.md`, `student_guide.md`, `RUBRIC.md`) và helper `lab/src/vi_text.py`. Không dùng ví dụ trong `docs/references/examples/` cho phần bắt buộc.
- **Khó khăn:**
  - Tiếng Việt có nhiều từ không dấu trùng với chữ ASCII ("sang", "nghe", "tin"), nên regex nghề nghiệp từng nuốt "sang" vào cụm "sang MLOps engineer". Đã sửa bằng danh sách `VI_ASCII_WORDS`.
  - "thích" nằm bên trong "yêu thích" và "giải thích", nên phải thêm lookbehind.
  - Phân biệt câu yêu cầu nhắc lại với câu khẳng định khi không có dấu `?`.
