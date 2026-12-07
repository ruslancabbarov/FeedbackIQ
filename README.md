# 📊 FeedbackIQ
### AI-Powered Customer Feedback Intelligence Platform

**FeedbackIQ** is an AI-powered customer feedback analysis platform designed to transform unstructured customer reviews into structured, actionable insights.

It analyzes customer sentiment, identifies key topics, detects potential sarcasm, evaluates prediction confidence, and highlights feedback that may require human review.

**Live Demo:** https://feedbackiq-d6adbs2mskccnvwpbzthyp.streamlit.app/#d-y-s-feedback-iq

**Backend API:** https://feedbackiq-0yye.onrender.com  

**API Documentation:** https://feedbackiq-0yye.onrender.com/docs  

**GitHub Repository:** https://github.com/ruslancabbarov/FeedbackIQ

---

# 🇦🇿 Azərbaycan dili

## 1. Layihə haqqında

Şirkətlər hər gün çoxsaylı müştəri rəyləri alırlar. Bu rəylərin əl ilə təhlili vaxt aparır, subyektiv yanaşmaya səbəb ola bilər və vacib biznes problemlərinin aşkarlanmasını çətinləşdirir.

**FeedbackIQ** bu prosesi süni intellekt vasitəsilə avtomatlaşdıraraq müştəri rəylərini strukturlaşdırılmış məlumatlara və biznes üçün faydalı nəticələrə çevirir.

Platformanın əsas məqsədi yalnız rəyləri təsnif etmək deyil, həm də müştəri təcrübəsindəki əsas problemləri müəyyənləşdirməyə kömək etməkdir.

### Əsas funksionallıqlar

- CSV və Excel fayllarından çoxsaylı müştəri rəylərinin yüklənməsi.
- Sentiment analizi: Positive, Neutral və Negative.
- Topic classification: Price, Service, Quality və Delivery.
- Sarkazm ehtimalının aşkarlanması.
- Hər analiz üçün confidence score.
- Human review tələb edən rəylərin müəyyənləşdirilməsi.
- Ümumi sentiment və topic statistikalarının hesablanması.
- İnteraktiv dashboard və feedback explorer.
- Məlumatların keyfiyyətinin yoxlanılması və təmizlənməsi.
-  Müxtəlif sütun adlarına malik CSV və Excel dataset-lərinin dəstəklənməsi.
- Feedback mətn sütununun avtomatik aşkarlanması və ya istifadəçi tərəfindən seçilməsi.
- Mövcud ID sütununun seçilməsi və ya avtomatik ID yaradılması.
- Müxtəlif dataset strukturlarının API üçün standart formata (`feedback_id`, `text`) çevrilməsi.
- Analizdən əvvəl məlumatların preview edilməsi və sütun uyğunluğunun yoxlanılması.

## 2. İstifadə olunan texnologiyalar

| Texnologiya | İstifadə məqsədi |
|---|---|
| Python | Əsas proqramlaşdırma dili |
| OpenAI GPT-4o-mini | Rəylərin AI əsaslı analizi |
| FastAPI | Backend və REST API |
| Streamlit | İnteraktiv istifadəçi interfeysi |
| Pandas | Data processing və cleaning |
| Plotly | İnteraktiv qrafiklər |
| Pydantic | Məlumatların strukturlaşdırılması və validasiyası |
| HTTPX | Frontend və backend arasında HTTP sorğuları |
| Pytest | Avtomatlaşdırılmış testlər |
| Git & GitHub | Versiya nəzarəti |
| Render | Backend deployment |
| Streamlit Community Cloud | Frontend deployment |

## 3. Model seçimi və texniki yanaşma

Layihədə OpenAI **GPT-4o-mini** modeli istifadə edilmişdir.

Bu modelin seçilməsinin əsas səbəbləri:

- Təbii dildə yazılmış rəyləri kontekst daxilində anlamaq qabiliyyəti.
- Azərbaycan və İngilis dillərində rəylərlə işləmək imkanı.
- Sentiment və mövzu təsnifatını vahid analiz prosesində həyata keçirmək.
- Daha böyük modellərlə müqayisədə xərc və cavab sürəti baxımından praktik seçim olması.

Bu yanaşmada ayrıca böyük ML modeli öyrətmək əvəzinə, hazır LLM API strukturlaşdırılmış analiz üçün istifadə olunur.

Modelin nəticələri əvvəlcədən müəyyən edilmiş kateqoriyalar və strukturlaşdırılmış cavab formatı əsasında emal edilir.

## 4. Sistem arxitekturası və workflow

### Ümumi sistem axını

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[CSV / Excel Upload]
    C --> D[FastAPI Backend]
    D --> E[File Validation]
    E --> F[Data Cleaning]
    F --> G[OpenAI GPT-4o-mini]
    G --> H[Structured Analysis]
    H --> I[Sentiment Classification]
    H --> J[Topic Classification]
    H --> K[Sarcasm Detection]
    I --> L[Confidence & Human Review]
    J --> L
    K --> L
    L --> M[Result Aggregation]
    M --> N[JSON Response]
    N --> O[Streamlit Dashboard]
    O --> P[Metrics, Charts & Feedback Explorer]
```

### Məlumatın emal mərhələləri

**1. Input & Column Mapping**

İstifadəçi CSV və ya Excel formatında müştəri rəylərini yükləyir. Sistem feedback mətn sütununu avtomatik aşkarlamağa çalışır və istifadəçiyə lazım gəldikdə sütunu əl ilə seçmək imkanı verir. Mövcud ID sütunu seçilə və ya avtomatik ID yaradıla bilər.

**2. Data Standardization**

Seçilmiş sütunlar backend-in qəbul etdiyi standart formata (`feedback_id`, `text`) çevrilir. Beləliklə, fərqli şirkətlərin müxtəlif column naming conventions istifadə edən dataset-ləri ilə işləmək mümkün olur.

**3. Validation**

Fayl formatı, ölçüsü və məlumatların uyğunluğu yoxlanılır. Dəstəklənməyən və ya boş fayllar üçün uyğun xəta cavabları qaytarılır.

**4. Data Cleaning**

Boş, yararsız və təkrarlanan məlumatlar müəyyən edilir. Təmizləmə nəticələri ayrıca statistik göstəricilərlə təqdim olunur.

**5. AI-Powered Analysis**

Hər rəy GPT-4o-mini vasitəsilə analiz edilir.

**6. Classification**

Sistem aşağıdakı nəticələri müəyyənləşdirir:

- Sentiment: Positive / Neutral / Negative
- Topics: Price / Service / Quality / Delivery
- Sarcasm: True / False

**7. Confidence & Human Review**

Modelin nəticəsinə confidence score təyin edilir. Aşağı inamlı və ya qeyri-müəyyən nəticələr əlavə insan yoxlaması üçün işarələnir.

**8. Aggregation**

Fərdi analiz nəticələri ümumi sentiment və topic statistikalarına çevrilir.

**9. Visualization**

Nəticələr interaktiv Streamlit dashboard-da göstərilir.

## 5. Sarkazm və qeyri-müəyyən rəylərin idarə edilməsi

Sarkazm sentiment analizində əsas çətinliklərdən biridir.

Məsələn:

> "Əla, sifarişim cəmi 3 həftəyə gəldi!"

Sözün səthi mənasına əsaslanan sistem bu rəyi Positive kimi təsnif edə bilər. Halbuki kontekst mənfi müştəri təcrübəsini ifadə edir.

FeedbackIQ bu problemi azaltmaq üçün:

- Rəyin yalnız açar sözlərinə deyil, ümumi kontekstinə diqqət yetirir.
- Sarkazm ehtimalını ayrıca analiz edir.
- Sentiment, topic və sarcasm nəticələrini strukturlaşdırılmış formada qaytarır.
- Confidence score və human review mexanizmlərindən istifadə edir.

**Human-in-the-loop yanaşması:** Modelin qeyri-müəyyən olduğu hallarda nəticə avtomatik olaraq tam etibarlı hesab edilmir. Belə rəylər insan tərəfindən yoxlanılmaq üçün ayrılır.

Bu yanaşma AI nəticələrinə kor-koranə güvənmək əvəzinə, insan nəzarətini prosesə daxil edir.

## 6. Model Evaluation və nəticələrin yoxlanılması

Modelin performansı ayrıca etiketlənmiş test dataset-i üzərində qiymətləndirilib.

Evaluation dataset:
- 30 etiketlənmiş rəy.
- 15 İngilis dili nümunəsi.
- 15 Azərbaycan dili nümunəsi.
- Hər sentiment sinfindən 10 nümunə.

### Sentiment Classification

| Metric | Result |
|---|---:|
| Accuracy | 90.00% |
| Macro F1-Score | 89.95% |

**Accuracy — 90.00%**

Modelin düzgün təsnif etdiyi nümunələrin ümumi nümunələrə nisbətini göstərir.

**Macro F1-Score — 89.95%**

Positive, Neutral və Negative siniflərinin F1-score göstəricilərinin bərabər çəkili ortalamasıdır. Bu göstərici hər sinfin performansını ayrıca nəzərə almağa imkan verir.

### Topic Classification

| Metric | Result |
|---|---:|
| Micro F1-Score | 97.06% |
| Exact Match Ratio | 93.33% |

**Micro F1-Score — 97.06%**

Bütün topic etiketləri üzrə ümumi precision və recall balansını qiymətləndirir.

**Exact Match Ratio — 93.33%**

Modelin bir rəy üçün proqnozlaşdırdığı bütün mövzuların ground-truth etiketləri ilə tam uyğun gəldiyi nümunələrin faizidir.

### Test yanaşması

Qiymətləndirmə zamanı:

- İngilis və Azərbaycan dillərində nümunələr yoxlanılıb.
- Hər üç sentiment sinfi test edilib.
- Çoxmövzulu rəylər yoxlanılıb.
- Sarkazm və qeyri-müəyyən ifadələr sınaqdan keçirilib.
- Xüsusi regression test nümunələri ilə əvvəlki problemlərin yenidən yaranmadığı yoxlanılıb.
- Avtomatlaşdırılmış testlər vasitəsilə API və əsas funksionallıqlar yoxlanılıb.

**Automated test results:** 90 tests passed.

> Qeyd: Evaluation dataset-in ölçüsü 30 nümunədir. Bu nəticələr daxili test göstəriciləridir və böyük, müstəqil real dünya dataset-i üzərində əldə edilmiş nəticələr kimi şərh edilməməlidir.

## 7. Dashboard və biznes metrikləri

Dashboard yalnız model nəticələrini göstərmir, həm də biznes baxımından faydalı göstəricilər təqdim edir.

| Dashboard Metric | Biznes baxımından əhəmiyyəti |
|---|---|
| Total Feedback | Analiz edilmiş rəylərin sayı |
| Positive Feedback % | Müştəri məmnuniyyətinin müsbət hissəsi |
| Negative Feedback % | Potensial problemlərin payı |
| Neutral Feedback % | Neytral təcrübələrin payı |
| Average Confidence | Model nəticələrinə orta inam səviyyəsi |
| Sarcastic Feedback | Sarkazm ehtimalı aşkarlanan rəylər |
| Human Review | İnsan yoxlaması tələb edən rəylər |
| Most Discussed Topic | Ən çox müzakirə olunan mövzu |

Bu göstəricilər şirkətlərə müştəri təcrübəsində hansı sahələrin daha çox problem yaratdığını müəyyən etməyə kömək edir.

## 8. Layihənin işə salınması

### Requirements

- Python 3.12
- OpenAI API Key
- Git

### Repository-ni klonlayın

```bash
git clone https://github.com/ruslancabbarov/FeedbackIQ.git
cd FeedbackIQ
```

### Virtual environment yaradın

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

### Dependencies quraşdırın

```bash
pip install -r requirements.txt
```

### Environment variables

`.env.example` faylını `.env` adı ilə kopyalayın və API açarınızı əlavə edin.

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
```

API açarınızı heç vaxt GitHub-a yükləməyin.

### Backend-i başladın

```bash
python -m uvicorn app.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### Frontend-i başladın

Yeni terminal açın və virtual environment-i aktivləşdirin:

```bash
python -m streamlit run streamlit_app.py
```

## 9. API

Əsas fayl analiz endpoint-i:

```http
POST /analyze/file
```

Request format:

```text
multipart/form-data
```

Request field:

```text
file: CSV or Excel file
```

API analiz nəticələrini JSON formatında qaytarır.

## 10. Təhlükəsizlik və texniki qərarlar

- API açarları environment variables vasitəsilə saxlanılır.
- `.env` faylı `.gitignore` daxilindədir.
- Fayl formatı və ölçüsü yoxlanılır.
- Boş və dəstəklənməyən fayllar üçün xəta cavabları mövcuddur.
- Backend və frontend ayrı deploy edilir.
- API vasitəsilə frontend və backend arasında əlaqə qurulur.

## 11. Gələcək inkişaf imkanları

- İnsan tərəfindən yoxlanılmış rəylər əsasında feedback loop.
- Daha böyük və müxtəlif dilləri əhatə edən evaluation dataset-i.
- Model confidence calibration.
- Sentiment və topic üzrə zaman əsaslı trend analizi.
- RAG vasitəsilə əvvəlki müştəri rəylərindən kontekstli axtarış.
- Müştəri problemləri üçün avtomatik prioritetləşdirmə.

---

# 🇬🇧 English Version

## 1. Project Overview

Businesses receive large volumes of customer feedback every day. Manually reviewing these messages is time-consuming, subjective, and makes it difficult to identify recurring customer experience issues.

**FeedbackIQ** automates this process using AI, transforming unstructured customer reviews into structured data and actionable business insights.

The goal is not simply to classify customer reviews, but also to help businesses understand recurring issues and customer sentiment patterns.

### Key Features

- Upload multiple customer reviews using CSV and Excel files.
- Sentiment classification: Positive, Neutral, and Negative.
- Topic classification: Price, Service, Quality, and Delivery.
- Potential sarcasm detection.
- Confidence scoring for predictions.
- Human review identification.
- Aggregated sentiment and topic statistics.
- Interactive dashboard and feedback explorer.
- Data quality checks and cleaning.
- Support for CSV and Excel datasets with different column naming conventions.
- Automatic detection or manual selection of the feedback text column.
- Optional selection of an existing ID column or automatic ID generation.
- Standardization of different dataset structures into the API-compatible format (`feedback_id`, `text`).
- Dataset preview and column validation before analysis.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenAI GPT-4o-mini | AI-powered feedback analysis |
| FastAPI | Backend and REST API |
| Streamlit | Interactive frontend |
| Pandas | Data processing and cleaning |
| Plotly | Interactive visualizations |
| Pydantic | Data validation and structured schemas |
| HTTPX | HTTP communication between frontend and backend |
| Pytest | Automated testing |
| Git & GitHub | Version control |
| Render | Backend deployment |
| Streamlit Community Cloud | Frontend deployment |

## 3. Model Selection and Technical Approach

The project uses **OpenAI GPT-4o-mini** for customer feedback analysis.

It was selected because of:

- Its ability to understand natural language and contextual meaning.
- Its support for both Azerbaijani and English feedback.
- Its ability to perform sentiment and topic classification within a unified analysis workflow.
- Its practical balance between response speed, cost, and analytical capabilities.

Instead of training a separate large machine learning model, the project uses an existing LLM API to perform structured classification and analysis.

The model's outputs are processed using predefined categories and a structured response format.

## 4. System Architecture and Workflow

### High-Level Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[CSV / Excel Upload]
    C --> D[FastAPI Backend]
    D --> E[File Validation]
    E --> F[Data Cleaning]
    F --> G[OpenAI GPT-4o-mini]
    G --> H[Structured Analysis]
    H --> I[Sentiment Classification]
    H --> J[Topic Classification]
    H --> K[Sarcasm Detection]
    I --> L[Confidence & Human Review]
    J --> L
    K --> L
    L --> M[Result Aggregation]
    M --> N[JSON Response]
    N --> O[Streamlit Dashboard]
    O --> P[Metrics, Charts & Feedback Explorer]
```

### Processing Pipeline

1.**1. Input & Column Mapping**

Users upload customer feedback in CSV or Excel format. The system attempts to automatically detect the feedback text column and allows users to select it manually when necessary. An existing ID column can be selected, or IDs can be generated automatically.

**2. Data Standardization**
The selected columns are transformed into the standardized format (`feedback_id`, `text`) expected by the backend. This enables the platform to process datasets from different companies with varying column naming conventions.

3. **Validation:** File format, size, and data compatibility are checked.
4. **Data Cleaning:** Empty, invalid, and duplicate records are identified and handled.
5. **AI Analysis:** Each feedback entry is analyzed using GPT-4o-mini.
6. **Classification:** Sentiment, topics, and potential sarcasm are identified.
7. **Confidence & Human Review:** Confidence scores are assigned, and uncertain predictions are flagged for human review.
8. **Aggregation:** Individual predictions are converted into overall statistics.
9. **Visualization:** Results are displayed through an interactive Streamlit dashboard.

## 5. Handling Sarcasm and Ambiguous Feedback

Sarcasm is a major challenge in sentiment analysis.

For example:

> "Great, my order arrived in just three weeks!"

A system relying only on positive keywords might incorrectly classify this feedback as Positive, even though the context expresses dissatisfaction.

FeedbackIQ addresses this challenge by:

- Considering the overall context rather than relying solely on individual keywords.
- Evaluating potential sarcasm separately.
- Returning structured sentiment, topic, and sarcasm predictions.
- Using confidence scores and human review mechanisms.

**Human-in-the-loop approach:** Predictions with uncertainty are flagged for additional human inspection rather than being treated as fully reliable.

This approach reduces blind reliance on AI-generated predictions and introduces human oversight into the analysis workflow.

## 6. Model Evaluation

Model performance was evaluated using a separately labeled test dataset.

Evaluation dataset:
- 30 labeled feedback samples.
- 15 English samples.
- 15 Azerbaijani samples.
- 10 samples per sentiment class.

### Sentiment Classification

| Metric | Result |
|---|---:|
| Accuracy | 90.00% |
| Macro F1-Score | 89.95% |

**Accuracy:** Measures the proportion of correctly classified samples.

**Macro F1-Score:** Calculates the F1-score independently for each sentiment class and averages them with equal weight.

### Topic Classification

| Metric | Result |
|---|---:|
| Micro F1-Score | 97.06% |
| Exact Match Ratio | 93.33% |

**Micro F1-Score:** Measures the overall precision-recall balance across all topic labels.

**Exact Match Ratio:** Measures the proportion of samples for which the complete predicted topic set exactly matches the ground-truth labels.

### Testing Approach

The evaluation process included:

- English and Azerbaijani feedback samples.
- All three sentiment categories.
- Multi-topic feedback.
- Sarcasm and ambiguous expressions.
- Regression tests to detect previously identified classification issues.
- Automated tests for core functionality and API behavior.

**Automated test results:** 90 tests passed.

> Note: The evaluation dataset contains 30 samples. These are internal evaluation results and should not be interpreted as large-scale real-world performance guarantees.

## 7. Dashboard and Business Metrics

The dashboard provides business-oriented insights in addition to individual model predictions.

| Dashboard Metric | Business Value |
|---|---|
| Total Feedback | Total number of analyzed reviews |
| Positive Feedback % | Share of positive customer experiences |
| Negative Feedback % | Share of potentially problematic experiences |
| Neutral Feedback % | Share of neutral experiences |
| Average Confidence | Average model confidence |
| Sarcastic Feedback | Number of potentially sarcastic reviews |
| Human Review | Reviews requiring additional inspection |
| Most Discussed Topic | Most frequently discussed topic |

These metrics help businesses identify recurring customer experience issues and understand which areas require attention.

## 8. Installation and Setup

### Requirements

- Python 3.12
- OpenAI API Key
- Git

### Clone the repository

```bash
git clone https://github.com/ruslancabbarov/FeedbackIQ.git
cd FeedbackIQ
```

### Create a virtual environment

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Copy `.env.example` to `.env` and add your API key.

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
```

Never commit your API key or `.env` file to GitHub.

### Start the backend

```bash
python -m uvicorn app.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the frontend

Open another terminal and activate the virtual environment:

```bash
python -m streamlit run streamlit_app.py
```

## 9. API

Main file analysis endpoint:

```http
POST /analyze/file
```

Request format:

```text
multipart/form-data
```

Request field:

```text
file: CSV or Excel file
```

The API returns analysis results in JSON format.

## 10. Security and Engineering Decisions

- API credentials are stored using environment variables.
- `.env` is excluded through `.gitignore`.
- File types and upload sizes are validated.
- Unsupported and empty files return appropriate error responses.
- Frontend and backend are deployed separately.
- The frontend communicates with the backend through the REST API.

## 11. Future Improvements

- Human-verified feedback loop.
- Larger and more diverse multilingual evaluation datasets.
- Confidence calibration.
- Time-based sentiment and topic trend analysis.
- Contextual search across historical customer feedback using RAG.
- Automatic prioritization of recurring customer issues.

---

**Built as part of the NV ProjectLab — AI Engineer Interview Task.**
