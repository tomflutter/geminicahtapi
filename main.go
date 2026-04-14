package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"

	"github.com/joho/godotenv"
)

// ─── Request / Response structs ───────────────────────────────────────────────

type ChatRequest struct {
	Mode  string `json:"mode"`
	Input string `json:"input"`
}

type ChatResponse struct {
	Result string `json:"result"`
}

// ─── Gemini API structs ────────────────────────────────────────────────────────

type GeminiRequest struct {
	SystemInstruction GeminiSystem    `json:"system_instruction"`
	Contents          []GeminiContent `json:"contents"`
	GenerationConfig  GenConfig       `json:"generationConfig"`
}

type GeminiSystem struct {
	Parts []GeminiPart `json:"parts"`
}

type GeminiContent struct {
	Role  string       `json:"role"`
	Parts []GeminiPart `json:"parts"`
}

type GeminiPart struct {
	Text string `json:"text"`
}

type GenConfig struct {
	Temperature     float64 `json:"temperature"`
	MaxOutputTokens int     `json:"maxOutputTokens"`
}

type GeminiResponse struct {
	Candidates []struct {
		Content struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

// ─── Main ──────────────────────────────────────────────────────────────────────

func main() {
	if err := godotenv.Load(); err != nil {
		log.Println("Warning: .env file not found, reading env vars from system")
	}

	http.HandleFunc("/api/chat", chatHandler)
	http.HandleFunc("/api/modes", modesHandler)
	http.HandleFunc("/health", healthHandler)

	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	log.Printf("🚀 Server running on :%s", port)
	log.Fatal(http.ListenAndServe(":"+port, nil))
}

// ─── Handlers ─────────────────────────────────────────────────────────────────

func chatHandler(w http.ResponseWriter, r *http.Request) {
	enableCORS(&w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		jsonError(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		jsonError(w, "Invalid request body", http.StatusBadRequest)
		return
	}
	if req.Input == "" {
		jsonError(w, "Field 'input' tidak boleh kosong", http.StatusBadRequest)
		return
	}

	result, err := callGemini(req.Mode, req.Input)
	if err != nil {
		jsonError(w, err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(ChatResponse{Result: result})
}

// GET /api/modes — kembalikan daftar mode yang tersedia
func modesHandler(w http.ResponseWriter, r *http.Request) {
	enableCORS(&w)
	modes := []map[string]string{
		{"id": "explain_code", "label": "Explain Code", "desc": "Jelaskan kode secara terstruktur"},
		{"id": "debug_error", "label": "Debug Error", "desc": "Analisis error & solusi langkah demi langkah"},
		{"id": "code_review", "label": "Code Review", "desc": "Review kualitas, keamanan, dan performa kode"},
		{"id": "generate_code", "label": "Generate Code", "desc": "Buat kode dari deskripsi / spesifikasi"},
		{"id": "optimize_code", "label": "Optimize Code", "desc": "Optimalkan kode untuk performa & keterbacaan"},
		{"id": "write_test", "label": "Write Test", "desc": "Buat unit test untuk kode yang diberikan"},
		{"id": "summarize", "label": "Summarize", "desc": "Ringkas teks / dokumentasi menjadi poin penting"},
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{"modes": modes})
}

func healthHandler(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// ─── Gemini caller ─────────────────────────────────────────────────────────────

func callGemini(mode, userInput string) (string, error) {
	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		return "", fmt.Errorf("GEMINI_API_KEY tidak ditemukan di environment")
	}

	systemPrompt, temp := buildPrompt(mode)

	geminiReq := GeminiRequest{
		SystemInstruction: GeminiSystem{
			Parts: []GeminiPart{{Text: systemPrompt}},
		},
		Contents: []GeminiContent{
			{
				Role:  "user",
				Parts: []GeminiPart{{Text: userInput}},
			},
		},
		GenerationConfig: GenConfig{
			Temperature:     temp,
			MaxOutputTokens: 8192,
		},
	}

	jsonData, err := json.Marshal(geminiReq)
	if err != nil {
		return "", fmt.Errorf("gagal marshal request: %w", err)
	}

	model := "gemini-2.5-flash-lite"
	url := fmt.Sprintf(
		"https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s",
		model, apiKey,
	)

	resp, err := http.Post(url, "application/json", bytes.NewBuffer(jsonData))
	if err != nil {
		return "", fmt.Errorf("gagal memanggil Gemini API: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("gagal membaca response: %w", err)
	}

	var geminiResp GeminiResponse
	if err := json.Unmarshal(body, &geminiResp); err != nil {
		return "", fmt.Errorf("response Gemini tidak valid: %w", err)
	}

	if geminiResp.Error != nil {
		return "", fmt.Errorf("Gemini error: %s", geminiResp.Error.Message)
	}

	if len(geminiResp.Candidates) == 0 || len(geminiResp.Candidates[0].Content.Parts) == 0 {
		return "", fmt.Errorf("Gemini tidak mengembalikan konten")
	}

	return geminiResp.Candidates[0].Content.Parts[0].Text, nil
}

// ─── Prompt builder ────────────────────────────────────────────────────────────

func buildPrompt(mode string) (systemPrompt string, temperature float64) {
	base := `Kamu adalah AI assistant ahli pemrograman. 
WAJIB gunakan Bahasa Indonesia yang jelas dan teknis.
Gunakan format Markdown untuk code block, heading, dan list.`

	switch mode {
	case "explain_code", "Explain Code":
		return base + `

## Tugas: Jelaskan Kode
Struktur jawaban:
1. **Ringkasan Singkat** — apa yang dilakukan kode ini (1-2 kalimat)
2. **Penjelasan Per Bagian** — uraikan setiap fungsi/blok penting
3. **Alur Eksekusi** — urutan langkah program berjalan
4. **Hal Penting** — pattern, library, atau konsep yang digunakan`, 0.3

	case "debug_error", "Debug Error":
		return base + `

## Tugas: Debug Error
Struktur jawaban:
1. **Identifikasi Error** — jenis dan penyebab utama error
2. **Root Cause** — mengapa error ini terjadi
3. **Solusi Langkah demi Langkah** — kode perbaikan yang konkret
4. **Pencegahan** — cara menghindari error serupa di masa depan`, 0.2

	case "code_review", "Code Review":
		return base + `

## Tugas: Code Review
Struktur jawaban:
1. **Ringkasan** — penilaian umum kualitas kode
2. **Masalah Kritis** 🔴 — bug, security issue, data race
3. **Peringatan** 🟡 — performa, memory leak, anti-pattern
4. **Saran Perbaikan** 🟢 — best practice, readability
5. **Contoh Kode Perbaikan** — snippet yang sudah diperbaiki`, 0.3

	case "generate_code", "Generate Code":
		return base + `

## Tugas: Generate Code
Struktur jawaban:
1. **Kode Lengkap** — implementasi yang bersih dan siap pakai
2. **Penjelasan Singkat** — apa yang dilakukan tiap bagian utama
3. **Cara Penggunaan** — contoh pemakaian / cara menjalankan
4. **Catatan** — dependency, asumsi, atau hal yang perlu diperhatikan`, 0.7

	case "optimize_code", "Optimize Code":
		return base + `

## Tugas: Optimasi Kode
Struktur jawaban:
1. **Analisis Masalah** — bottleneck atau inefisiensi yang ditemukan
2. **Kode Sebelum vs Sesudah** — perbandingan jelas
3. **Penjelasan Optimasi** — mengapa versi baru lebih baik
4. **Kompleksitas** — perubahan time/space complexity jika relevan`, 0.3

	case "write_test", "Write Test":
		return base + `

## Tugas: Buat Unit Test
Struktur jawaban:
1. **Test Cases** — daftar skenario yang diuji (happy path, edge case, error)
2. **Kode Test Lengkap** — menggunakan testing framework yang sesuai bahasa
3. **Cara Menjalankan** — perintah untuk run test
4. **Coverage** — bagian kode mana saja yang dicakup`, 0.2

	default: // summarize
		return base + `

## Tugas: Rangkum Teks
Struktur jawaban:
1. **Inti Utama** — ide pokok dalam 2-3 kalimat
2. **Poin-Poin Penting** — bullet list insight utama
3. **Kesimpulan** — takeaway yang actionable`, 0.5
	}
}

// ─── Helpers ───────────────────────────────────────────────────────────────────

func enableCORS(w *http.ResponseWriter) {
	(*w).Header().Set("Access-Control-Allow-Origin", "*")
	(*w).Header().Set("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
	(*w).Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
}

func jsonError(w http.ResponseWriter, msg string, code int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}