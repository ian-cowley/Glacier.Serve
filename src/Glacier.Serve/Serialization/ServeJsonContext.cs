namespace Glacier.Serve.Serialization;

using System.Collections.Generic;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Routing;

public sealed class UpstreamTimings
{
    [JsonPropertyName("prompt_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PromptN { get; set; }

    [JsonPropertyName("prompt_ms")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PromptMs { get; set; }

    [JsonPropertyName("prompt_per_second")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PromptPerSecond { get; set; }

    [JsonPropertyName("predicted_n")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PredictedN { get; set; }

    [JsonPropertyName("predicted_ms")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PredictedMs { get; set; }

    [JsonPropertyName("predicted_per_second")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? PredictedPerSecond { get; set; }
}

public sealed class ChatCompletionResponse
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("object")] public string Object { get; set; } = "chat.completion";
    [JsonPropertyName("created")] public long Created { get; set; }
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("choices")] public List<ChatChoice> Choices { get; set; } = [];
    [JsonPropertyName("usage")] public ChatUsage? Usage { get; set; }
    [JsonPropertyName("timings")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public UpstreamTimings? Timings { get; set; }
}

public sealed class ChatChoice
{
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("message")] public ChatMessage Message { get; set; } = new();
    [JsonPropertyName("finish_reason")] public string? FinishReason { get; set; }
}

public sealed class CompletionResponse
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("object")] public string Object { get; set; } = "text_completion";
    [JsonPropertyName("created")] public long Created { get; set; }
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("choices")] public List<CompletionChoice> Choices { get; set; } = [];
    [JsonPropertyName("usage")] public ChatUsage? Usage { get; set; }
}

public sealed class CompletionChoice
{
    [JsonPropertyName("text")] public string Text { get; set; } = string.Empty;
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("finish_reason")] public string? FinishReason { get; set; }
}

public sealed class ChatUsage
{
    [JsonPropertyName("prompt_tokens")] public int PromptTokens { get; set; }
    [JsonPropertyName("completion_tokens")] public int CompletionTokens { get; set; }
    [JsonPropertyName("total_tokens")] public int TotalTokens { get; set; }
}

public sealed class ApiErrorResponse
{
    [JsonPropertyName("error")] public ApiErrorDetail Error { get; set; } = new();
}

public sealed class ApiErrorDetail
{
    [JsonPropertyName("message")] public string Message { get; set; } = string.Empty;
    [JsonPropertyName("type")] public string Type { get; set; } = "invalid_request_error";
}

public sealed class ModelListResponse
{
    [JsonPropertyName("object")] public string Object { get; set; } = "list";
    [JsonPropertyName("data")] public List<ModelCard> Data { get; set; } = [];
}

public sealed class ModelCard
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("object")] public string Object { get; set; } = "model";
    [JsonPropertyName("created")] public long Created { get; set; }
    [JsonPropertyName("owned_by")] public string OwnedBy { get; set; } = "glacier";
}

public sealed class OllamaChatChunk
{
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("message")] public ChatMessage? Message { get; set; }
    [JsonPropertyName("done")] public bool Done { get; set; }
    [JsonPropertyName("done_reason")] public string? DoneReason { get; set; }
    [JsonPropertyName("prompt_eval_count")] public int? PromptEvalCount { get; set; }
    [JsonPropertyName("eval_count")] public int? EvalCount { get; set; }
}

public sealed class OllamaGenerateChunk
{
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("response")] public string Response { get; set; } = string.Empty;
    [JsonPropertyName("done")] public bool Done { get; set; }
    [JsonPropertyName("done_reason")] public string? DoneReason { get; set; }
    [JsonPropertyName("prompt_eval_count")] public int? PromptEvalCount { get; set; }
    [JsonPropertyName("eval_count")] public int? EvalCount { get; set; }
}

public sealed class OllamaTagsResponse
{
    [JsonPropertyName("models")] public List<OllamaModelItem> Models { get; set; } = [];
}

public sealed class OllamaModelItem
{
    [JsonPropertyName("name")] public string Name { get; set; } = string.Empty;
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("modified_at")] public string ModifiedAt { get; set; } = string.Empty;
    [JsonPropertyName("size")] public long Size { get; set; }
}

public sealed class HealthCheckResponse
{
    [JsonPropertyName("status")] public string Status { get; set; } = "ok";
    [JsonPropertyName("server")] public string Server { get; set; } = "Glacier.Serve";
    [JsonPropertyName("engine")] public string Engine { get; set; } = "ContinuousBatchEngine";
    [JsonPropertyName("backend")] public string? Backend { get; set; }
    [JsonPropertyName("gpu_accelerated")] public bool? GpuAccelerated { get; set; }
    [JsonPropertyName("paged_attention")] public bool PagedAttention { get; set; } = true;
    [JsonPropertyName("active_batches")] public int ActiveBatches { get; set; }
    [JsonPropertyName("waiting_queue")] public int WaitingQueue { get; set; }
    [JsonPropertyName("free_kv_blocks")] public int FreeKvBlocks { get; set; }
    [JsonPropertyName("total_kv_blocks")] public int TotalKvBlocks { get; set; }
    [JsonPropertyName("tokens_generated")] public long TokensGenerated { get; set; }
    [JsonPropertyName("throughput_tok_s")] public double ThroughputTokS { get; set; }
    [JsonPropertyName("expert_slab_hit_percent")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ExpertSlabHitPercent { get; set; }
    [JsonPropertyName("fate_prefetches_issued")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? FatePrefetchesIssued { get; set; }
    [JsonPropertyName("fate_prefetch_hits")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? FatePrefetchHits { get; set; }
    [JsonPropertyName("fate_recall_percent")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? FateRecallPercent { get; set; }
    [JsonPropertyName("strixe2_cold_layers")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Strixe2ColdLayers { get; set; }
    [JsonPropertyName("strixe2_htq2_hits")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? Strixe2Htq2Hits { get; set; }
    [JsonPropertyName("prefill_precision")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PrefillPrecision { get; set; }
    [JsonPropertyName("kv_tier")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? KvTier { get; set; }
    [JsonPropertyName("clasp_enabled")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ClaspEnabled { get; set; }
    [JsonPropertyName("clasp_rounds")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? ClaspRounds { get; set; }
    [JsonPropertyName("eagle3_rounds")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? Eagle3Rounds { get; set; }
    [JsonPropertyName("modes_top_p")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public float? ModesTopP { get; set; }
    [JsonPropertyName("moe_spec_budget")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MoeSpecBudget { get; set; }
    [JsonPropertyName("mtp_shortlist_rows")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MtpShortlistRows { get; set; }
    [JsonPropertyName("paged_decode_graph_launches")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? PagedDecodeGraphLaunches { get; set; }
    [JsonPropertyName("quest_pages_scored")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? QuestPagesScored { get; set; }
    [JsonPropertyName("mflashkv_prefetches_issued")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MFlashKvPrefetchesIssued { get; set; }
    [JsonPropertyName("mflashkv_prefetch_hits")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MFlashKvPrefetchHits { get; set; }
    [JsonPropertyName("sleep_state")] public string? SleepState { get; set; }
    [JsonPropertyName("pending_dreams")] public int? PendingDreams { get; set; }
    [JsonPropertyName("devices")] public List<AcceleratorDeviceStatus>? Devices { get; set; }
    [JsonPropertyName("npu_devices")] public List<AcceleratorDeviceStatus>? NpuDevices { get; set; }
    [JsonPropertyName("npu_sidecar")] public NpuSidecarStatus? NpuSidecar { get; set; }
}

public sealed class AcceleratorDeviceStatus
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("name")] public string Name { get; set; } = string.Empty;
    [JsonPropertyName("vendor")] public string Vendor { get; set; } = string.Empty;
    [JsonPropertyName("type")] public string Type { get; set; } = string.Empty;
    [JsonPropertyName("is_npu")] public bool IsNpu { get; set; }
    [JsonPropertyName("dedicated_vram_bytes")] public ulong DedicatedVramBytes { get; set; }
    [JsonPropertyName("shared_vram_bytes")] public ulong SharedVramBytes { get; set; }
    [JsonPropertyName("dedicated_vram_gb")] public double DedicatedVramGb { get; set; }
    [JsonPropertyName("shared_vram_gb")] public double SharedVramGb { get; set; }
    [JsonPropertyName("recommended_engine")] public string RecommendedEngine { get; set; } = string.Empty;
    [JsonPropertyName("supported_engines")] public List<string> SupportedEngines { get; set; } = [];
}

public sealed class NpuSidecarStatus
{
    [JsonPropertyName("available")] public bool Available { get; set; }
    [JsonPropertyName("base_url")] public string? BaseUrl { get; set; }
    [JsonPropertyName("runtime")] public string? Runtime { get; set; }
    [JsonPropertyName("models")] public List<string> Models { get; set; } = [];
    [JsonPropertyName("latency_ms")] public double? LatencyMs { get; set; }
}

public sealed class SleepStatusResponse
{
    [JsonPropertyName("enabled")] public bool Enabled { get; set; }
    [JsonPropertyName("state")] public string State { get; set; } = "Disabled";
    [JsonPropertyName("completed_cycles")] public int CompletedCycles { get; set; }
    [JsonPropertyName("total_dreams_consolidated")] public int TotalDreamsConsolidated { get; set; }
    [JsonPropertyName("pending_dreams")] public int PendingDreams { get; set; }
}

public sealed class SleepTriggerResponse
{
    [JsonPropertyName("triggered")] public bool Triggered { get; set; }
    [JsonPropertyName("state")] public string State { get; set; } = "Disabled";
    [JsonPropertyName("expert_slot_index")] public int? ExpertSlotIndex { get; set; }
    [JsonPropertyName("total_dreams")] public int TotalDreams { get; set; }
    [JsonPropertyName("accepted_dreams")] public int AcceptedDreams { get; set; }
    [JsonPropertyName("acceptance_rate")] public float AcceptanceRate { get; set; }
    [JsonPropertyName("initial_loss")] public float InitialLoss { get; set; }
    [JsonPropertyName("final_loss")] public float FinalLoss { get; set; }
    [JsonPropertyName("synaptic_pruning_succeeded")] public bool SynapticPruningSucceeded { get; set; }
}

/// <summary>
/// AOT-safe status payload for <c>GET /api/sleep/status</c> and <c>POST /api/sleep/trigger</c>.
/// </summary>
public sealed class SleepMemoryStatusResponse
{
    [JsonPropertyName("enabled")] public bool Enabled { get; init; }
    [JsonPropertyName("token_budget")] public int TokenBudget { get; init; }
    [JsonPropertyName("state")] public required string State { get; init; }
    [JsonPropertyName("raw_chunks")] public int RawChunks { get; init; }
    [JsonPropertyName("retained_traces")] public int RetainedTraces { get; init; }
    [JsonPropertyName("pruned_chunks")] public int PrunedChunks { get; init; }
    [JsonPropertyName("sleep_cycles")] public int SleepCycles { get; init; }
    [JsonPropertyName("dreams_consolidated")] public int DreamsConsolidated { get; init; }
    [JsonPropertyName("pending_dreams")] public int PendingDreams { get; init; }
    [JsonPropertyName("last_selected_traces")] public int LastSelectedTraces { get; init; }
    [JsonPropertyName("last_packed_tokens")] public int LastPackedTokens { get; init; }
    [JsonPropertyName("last_elapsed_ms")] public double LastElapsedMs { get; init; }

    [JsonPropertyName("npu_embeddings_active")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? NpuEmbeddingsActive { get; init; }

    [JsonPropertyName("embedding_dimensions")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? EmbeddingDimensions { get; init; }

    [JsonPropertyName("embedding_endpoint")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EmbeddingEndpoint { get; init; }

    [JsonPropertyName("embedding_model")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EmbeddingModel { get; init; }
}

/// <summary>
/// AOT-safe status payload for <c>GET /api/bounce/status</c>.
/// </summary>
public sealed class BounceStatusResponse
{
    [JsonPropertyName("primary_endpoint")] public required string PrimaryEndpoint { get; init; }
    [JsonPropertyName("critic_endpoint")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CriticEndpoint { get; init; }
    [JsonPropertyName("compiler_bounce_enabled")] public bool CompilerBounceEnabled { get; init; }
    [JsonPropertyName("verify_first")] public bool VerifyFirst { get; init; }
    [JsonPropertyName("escalate_on_fail")] public bool EscalateOnFail { get; init; }
    [JsonPropertyName("max_repairs")] public int MaxRepairs { get; init; }
    [JsonPropertyName("total_requests")] public long TotalRequests { get; init; }
    [JsonPropertyName("bypassed_requests")] public long BypassedRequests { get; init; }
    [JsonPropertyName("critic_assisted_requests")] public long CriticAssistedRequests { get; init; }
    [JsonPropertyName("critic_fallbacks")] public long CriticFallbacks { get; init; }
    [JsonPropertyName("verifier_checks")] public long VerifierChecks { get; init; }
    [JsonPropertyName("verifier_first_pass_ok")] public long VerifierFirstPassOk { get; init; }
    [JsonPropertyName("repair_attempts")] public long RepairAttempts { get; init; }
    [JsonPropertyName("repairs_succeeded")] public long RepairsSucceeded { get; init; }
    [JsonPropertyName("escalations_triggered")] public long EscalationsTriggered { get; init; }
    [JsonPropertyName("escalations_succeeded")] public long EscalationsSucceeded { get; init; }
}

/// <summary>
/// Outbound AOT-safe chat payload used by <c>PeerBounceService</c>.
/// </summary>
public sealed class BounceChatPayload
{
    [JsonPropertyName("model")] public required string Model { get; init; }
    [JsonPropertyName("messages")] public required ChatMessage[] Messages { get; init; }
    [JsonPropertyName("temperature")] public double Temperature { get; init; }
    [JsonPropertyName("max_tokens")] public int MaxTokens { get; init; }
    [JsonPropertyName("stream")] public bool Stream { get; init; }
    [JsonPropertyName("reasoning_effort")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningEffort { get; init; }
    [JsonPropertyName("chat_template_kwargs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ChatTemplateKwargs? ChatTemplateKwargs { get; init; }
}

/// <summary>
/// Inbound AOT-safe request payload for <c>MapPeerBounce</c> chat endpoints with bounce-appropriate defaults.
/// </summary>
public sealed class BounceChatRequest
{
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("messages")] public List<ChatMessage>? Messages { get; set; }
    [JsonPropertyName("temperature")] public double Temperature { get; set; } = 0.0;
    [JsonPropertyName("max_tokens")] public int MaxTokens { get; set; } = 1024;
    [JsonPropertyName("stream")] public bool Stream { get; set; }
    [JsonPropertyName("reasoning_effort")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningEffort { get; set; }
    [JsonPropertyName("chat_template_kwargs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ChatTemplateKwargs? ChatTemplateKwargs { get; set; }
}

public sealed class ChatCompletionChunkResponse
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("object")] public string Object { get; init; } = "chat.completion.chunk";
    [JsonPropertyName("created")] public long Created { get; init; }
    [JsonPropertyName("model")] public required string Model { get; init; }
    [JsonPropertyName("choices")] public required ChatChunkChoice[] Choices { get; init; }
}

public sealed class ChatChunkChoice
{
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("delta")] public required ChatChunkDelta Delta { get; init; }
    [JsonPropertyName("finish_reason")] public string? FinishReason { get; init; }
}

public sealed class ChatChunkDelta
{
    [JsonPropertyName("role")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Role { get; init; }

    [JsonPropertyName("content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Content { get; init; }
}

public sealed class TensorDto
{
    [JsonPropertyName("rank")] public int Rank { get; set; }
    [JsonPropertyName("shape")] public int[] Shape { get; set; } = [];
    [JsonPropertyName("length")] public int Length { get; set; }
    [JsonPropertyName("data")] public float[] Data { get; set; } = [];
}

public sealed class HarnessDiagnosticPayload
{
    [JsonPropertyName("diagnostic_id")] public string? DiagnosticId { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
}

// =========================================================================
// OpenAI-Compatible Multimodal Media DTOs (100% Native AOT Source-Generated)
// =========================================================================

public sealed class OpenAiSpeechRequest
{
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("input")] public string Input { get; set; } = string.Empty;
    [JsonPropertyName("voice")] public string? Voice { get; set; }
    [JsonPropertyName("speed")] public float? Speed { get; set; }
    [JsonPropertyName("response_format")] public string? ResponseFormat { get; set; }
    [JsonPropertyName("pitch_scale")] public float? PitchScale { get; set; }
    [JsonPropertyName("energy_scale")] public float? EnergyScale { get; set; }
    [JsonPropertyName("instructions")] public string? Instructions { get; set; }
    [JsonPropertyName("locale")] public string? Locale { get; set; }
    [JsonPropertyName("reference_audio_b64")] public string? ReferenceAudioB64 { get; set; }
    [JsonPropertyName("reference_text")] public string? ReferenceText { get; set; }
}

public sealed class OpenAiTranscriptionResponse
{
    [JsonPropertyName("text")] public string Text { get; set; } = string.Empty;
}

public sealed class OpenAiVerboseTranscriptionResponse
{
    [JsonPropertyName("task")] public string Task { get; set; } = "transcribe";
    [JsonPropertyName("language")] public string? Language { get; set; }
    [JsonPropertyName("duration")] public double? Duration { get; set; }
    [JsonPropertyName("text")] public string Text { get; set; } = string.Empty;
    [JsonPropertyName("segments")] public List<OpenAiTranscriptionSegmentDto>? Segments { get; set; }
    [JsonPropertyName("words")] public List<OpenAiTranscriptionWordDto>? Words { get; set; }
}

public sealed class OpenAiTranscriptionSegmentDto
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("start")] public double Start { get; set; }
    [JsonPropertyName("end")] public double End { get; set; }
    [JsonPropertyName("text")] public string Text { get; set; } = string.Empty;
    [JsonPropertyName("confidence")] public float Confidence { get; set; } = 1.0f;
}

public sealed class OpenAiTranscriptionWordDto
{
    [JsonPropertyName("word")] public string Word { get; set; } = string.Empty;
    [JsonPropertyName("start")] public double Start { get; set; }
    [JsonPropertyName("end")] public double End { get; set; }
    [JsonPropertyName("confidence")] public float Confidence { get; set; } = 1.0f;
}

public sealed class OpenAiImageGenerationRequest
{
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("prompt")] public string Prompt { get; set; } = string.Empty;
    [JsonPropertyName("negative_prompt")] public string? NegativePrompt { get; set; }
    [JsonPropertyName("size")] public string? Size { get; set; }
    [JsonPropertyName("n")] public int? N { get; set; }
    [JsonPropertyName("steps")] public int? Steps { get; set; }
    [JsonPropertyName("cfg_scale")] public float? CfgScale { get; set; }
    [JsonPropertyName("guidance_scale")] public float? GuidanceScale { get; set; }
    [JsonPropertyName("seed")] public int? Seed { get; set; }
    [JsonPropertyName("solver")] public string? Solver { get; set; }
    [JsonPropertyName("guidance_mode")] public string? GuidanceMode { get; set; }
    [JsonPropertyName("response_format")] public string? ResponseFormat { get; set; }
}

public sealed class OpenAiImageGenerationResponse
{
    [JsonPropertyName("created")] public long Created { get; set; }
    [JsonPropertyName("data")] public List<OpenAiImageDataDto> Data { get; set; } = [];
}

public sealed class OpenAiImageDataDto
{
    [JsonPropertyName("b64_json")] public string? B64Json { get; set; }
    [JsonPropertyName("format")] public string? Format { get; set; }
    [JsonPropertyName("width")] public int? Width { get; set; }
    [JsonPropertyName("height")] public int? Height { get; set; }
    [JsonPropertyName("revised_prompt")] public string? RevisedPrompt { get; set; }
}

public sealed class OpenAiVideoGenerationRequest
{
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("prompt")] public string Prompt { get; set; } = string.Empty;
    [JsonPropertyName("negative_prompt")] public string? NegativePrompt { get; set; }
    [JsonPropertyName("width")] public int? Width { get; set; }
    [JsonPropertyName("height")] public int? Height { get; set; }
    [JsonPropertyName("num_frames")] public int? NumFrames { get; set; }
    [JsonPropertyName("fps")] public int? Fps { get; set; }
    [JsonPropertyName("steps")] public int? Steps { get; set; }
    [JsonPropertyName("cfg_scale")] public float? CfgScale { get; set; }
    [JsonPropertyName("seed")] public int? Seed { get; set; }
    [JsonPropertyName("solver")] public string? Solver { get; set; }
    [JsonPropertyName("guidance_mode")] public string? GuidanceMode { get; set; }
    [JsonPropertyName("motion")] public string? Motion { get; set; }
    [JsonPropertyName("format")] public string? Format { get; set; }
    [JsonPropertyName("first_frame_b64")] public string? FirstFrameB64 { get; set; }
    [JsonPropertyName("last_frame_b64")] public string? LastFrameB64 { get; set; }
    [JsonPropertyName("strength")] public float? Strength { get; set; }
    [JsonPropertyName("duration_sec")] public float? DurationSec { get; set; }
    [JsonPropertyName("upscale")] public bool? Upscale { get; set; }
    /// <summary>Optional named preset (<c>fast</c> = steps 4 / shift 5.0 / motion 5; <c>hero</c> = steps 5 / shift 7.0 / motion 5).</summary>
    [JsonPropertyName("preset")] public string? Preset { get; set; }
    [JsonPropertyName("shift")] public float? Shift { get; set; }
    [JsonPropertyName("motion_frames")] public int? MotionFrames { get; set; }
    [JsonPropertyName("light_vae_path")] public string? LightVaePath { get; set; }
    [JsonPropertyName("response_format")] public string? ResponseFormat { get; set; }
}

public sealed class OpenAiVideoGenerationResponse
{
    [JsonPropertyName("created")] public long Created { get; set; }
    [JsonPropertyName("format")] public string Format { get; set; } = "apng";
    [JsonPropertyName("mime_type")] public string MimeType { get; set; } = "image/apng";
    [JsonPropertyName("width")] public int Width { get; set; }
    [JsonPropertyName("height")] public int Height { get; set; }
    [JsonPropertyName("num_frames")] public int NumFrames { get; set; }
    [JsonPropertyName("fps")] public int Fps { get; set; }
    [JsonPropertyName("elapsed_ms")] public long ElapsedMs { get; set; }
    [JsonPropertyName("b64_json")] public string B64Json { get; set; } = string.Empty;
    [JsonPropertyName("has_audio")] public bool? HasAudio { get; set; }
    [JsonPropertyName("audio_b64")] public string? AudioB64 { get; set; }
    [JsonPropertyName("audio_sample_rate")] public int? AudioSampleRate { get; set; }
    [JsonPropertyName("audio_channels")] public int? AudioChannels { get; set; }
}

public sealed class OpenAiEmbeddingRequest
{
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("input")] public JsonElement? Input { get; set; }
    [JsonPropertyName("image")] public string? Image { get; set; }
    [JsonPropertyName("audio")] public string? Audio { get; set; }
    [JsonPropertyName("dimensions")] public int? Dimensions { get; set; }
    [JsonPropertyName("encoding_format")] public string? EncodingFormat { get; set; }
}

public sealed class OpenAiEmbeddingResponse
{
    [JsonPropertyName("object")] public string Object { get; set; } = "list";
    [JsonPropertyName("model")] public string Model { get; set; } = string.Empty;
    [JsonPropertyName("data")] public List<OpenAiEmbeddingDataDto> Data { get; set; } = [];
    [JsonPropertyName("usage")] public OpenAiEmbeddingUsageDto Usage { get; set; } = new();
}

public sealed class OpenAiEmbeddingDataDto
{
    [JsonPropertyName("object")] public string Object { get; set; } = "embedding";
    [JsonPropertyName("index")] public int Index { get; set; }
    [JsonPropertyName("embedding")] public float[] Embedding { get; set; } = [];
    [JsonPropertyName("modality")] public string? Modality { get; set; }
}

public sealed class OpenAiEmbeddingUsageDto
{
    [JsonPropertyName("prompt_tokens")] public int PromptTokens { get; set; }
    [JsonPropertyName("total_tokens")] public int TotalTokens { get; set; }
}

public sealed class MediaCapabilitiesResponse
{
    [JsonPropertyName("topology")] public string Topology { get; set; } = string.Empty;
    [JsonPropertyName("dit_device")] public string DitDevice { get; set; } = string.Empty;
    [JsonPropertyName("vae_device")] public string VaeDevice { get; set; } = string.Empty;
    [JsonPropertyName("text_encoder_device")] public string TextEncoderDevice { get; set; } = string.Empty;
    [JsonPropertyName("supports_concurrent_stage_overlap")] public bool SupportsConcurrentStageOverlap { get; set; }
    [JsonPropertyName("requires_dit_eviction_before_vae")] public bool RequiresDitEvictionBeforeVae { get; set; }
    [JsonPropertyName("recommend_async_block_streaming")] public bool RecommendAsyncBlockStreaming { get; set; }
    [JsonPropertyName("rationale")] public string Rationale { get; set; } = string.Empty;
    [JsonPropertyName("primary_gpu")] public MediaDeviceCapabilityDto? PrimaryGpu { get; set; }
    [JsonPropertyName("secondary_gpu")] public MediaDeviceCapabilityDto? SecondaryGpu { get; set; }
    [JsonPropertyName("engines")] public MediaLoadedEnginesDto Engines { get; set; } = new();
}

public sealed class MediaDeviceCapabilityDto
{
    [JsonPropertyName("backend")] public string Backend { get; set; } = string.Empty;
    [JsonPropertyName("device_name")] public string DeviceName { get; set; } = string.Empty;
    [JsonPropertyName("arch")] public string Arch { get; set; } = string.Empty;
    [JsonPropertyName("total_vram_bytes")] public ulong TotalVramBytes { get; set; }
    [JsonPropertyName("safe_available_bytes")] public ulong SafeAvailableBytes { get; set; }
    [JsonPropertyName("is_integrated_apu")] public bool IsIntegratedApu { get; set; }
    [JsonPropertyName("wmma_available")] public bool WmmaAvailable { get; set; }
    [JsonPropertyName("mma_q8_available")] public bool MmaQ8Available { get; set; }
    [JsonPropertyName("warp_size")] public int WarpSize { get; set; }
}

public sealed class MediaLoadedEnginesDto
{
    [JsonPropertyName("tts_loaded")] public bool TtsLoaded { get; set; }
    [JsonPropertyName("tts_model")] public string? TtsModel { get; set; }
    [JsonPropertyName("tts_backend")] public string? TtsBackend { get; set; }
    [JsonPropertyName("tts_neural")] public bool TtsNeural { get; set; }
    [JsonPropertyName("tts_sample_rate")] public int? TtsSampleRate { get; set; }
    [JsonPropertyName("tts_voices")] public List<string>? TtsVoices { get; set; }

    [JsonPropertyName("stt_loaded")] public bool SttLoaded { get; set; }
    [JsonPropertyName("stt_model")] public string? SttModel { get; set; }
    [JsonPropertyName("stt_backend")] public string? SttBackend { get; set; }
    [JsonPropertyName("stt_local")] public bool SttLocal { get; set; }

    [JsonPropertyName("image_loaded")] public bool ImageLoaded { get; set; }
    [JsonPropertyName("image_model")] public string? ImageModel { get; set; }
    [JsonPropertyName("image_backend")] public string? ImageBackend { get; set; }

    [JsonPropertyName("video_loaded")] public bool VideoLoaded { get; set; }
    [JsonPropertyName("video_model")] public string? VideoModel { get; set; }
    [JsonPropertyName("video_backend")] public string? VideoBackend { get; set; }
    [JsonPropertyName("video_has_audio")] public bool? VideoHasAudio { get; set; }

    [JsonPropertyName("embeddings_loaded")] public bool EmbeddingsLoaded { get; set; }
    [JsonPropertyName("embeddings_model")] public string? EmbeddingsModel { get; set; }
    [JsonPropertyName("embeddings_backend")] public string? EmbeddingsBackend { get; set; }
    [JsonPropertyName("embeddings_dimensions")] public int? EmbeddingsDimensions { get; set; }
    [JsonPropertyName("embeddings_supports_images")] public bool EmbeddingsSupportsImages { get; set; }
    [JsonPropertyName("embeddings_supports_audio")] public bool EmbeddingsSupportsAudio { get; set; }
    [JsonPropertyName("embeddings_supported_dimensions")] public List<int>? EmbeddingsSupportedDimensions { get; set; }
}

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    PropertyNameCaseInsensitive = true,
    NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(InferenceRequest))]
[JsonSerializable(typeof(OllamaOptions))]
[JsonSerializable(typeof(ChatMessage))]
[JsonSerializable(typeof(OpenAiToolCall))]
[JsonSerializable(typeof(OpenAiToolCallFunction))]
[JsonSerializable(typeof(List<OpenAiToolCall>))]
[JsonSerializable(typeof(ChatTemplateKwargs))]
[JsonSerializable(typeof(StreamOptions))]
[JsonSerializable(typeof(ChatCompletionResponse))]
[JsonSerializable(typeof(UpstreamTimings))]
[JsonSerializable(typeof(ChatChoice))]
[JsonSerializable(typeof(CompletionResponse))]
[JsonSerializable(typeof(CompletionChoice))]
[JsonSerializable(typeof(ChatUsage))]
[JsonSerializable(typeof(ApiErrorResponse))]
[JsonSerializable(typeof(ApiErrorDetail))]
[JsonSerializable(typeof(ModelListResponse))]
[JsonSerializable(typeof(ModelCard))]
[JsonSerializable(typeof(OllamaChatChunk))]
[JsonSerializable(typeof(OllamaGenerateChunk))]
[JsonSerializable(typeof(OllamaTagsResponse))]
[JsonSerializable(typeof(OllamaModelItem))]
[JsonSerializable(typeof(TensorDto))]
[JsonSerializable(typeof(HealthCheckResponse))]
[JsonSerializable(typeof(AcceleratorDeviceStatus))]
[JsonSerializable(typeof(List<AcceleratorDeviceStatus>))]
[JsonSerializable(typeof(NpuSidecarStatus))]
[JsonSerializable(typeof(List<string>))]
[JsonSerializable(typeof(SleepStatusResponse))]
[JsonSerializable(typeof(SleepTriggerResponse))]
[JsonSerializable(typeof(SleepMemoryStatusResponse))]
[JsonSerializable(typeof(BounceStatusResponse))]
[JsonSerializable(typeof(BounceChatPayload))]
[JsonSerializable(typeof(BounceChatRequest))]
[JsonSerializable(typeof(ChatCompletionChunkResponse))]
[JsonSerializable(typeof(ChatChunkChoice))]
[JsonSerializable(typeof(ChatChunkDelta))]
[JsonSerializable(typeof(HarnessDiagnosticPayload))]
[JsonSerializable(typeof(OpenAiSpeechRequest))]
[JsonSerializable(typeof(OpenAiTranscriptionResponse))]
[JsonSerializable(typeof(OpenAiVerboseTranscriptionResponse))]
[JsonSerializable(typeof(OpenAiTranscriptionSegmentDto))]
[JsonSerializable(typeof(List<OpenAiTranscriptionSegmentDto>))]
[JsonSerializable(typeof(OpenAiTranscriptionWordDto))]
[JsonSerializable(typeof(List<OpenAiTranscriptionWordDto>))]
[JsonSerializable(typeof(OpenAiImageGenerationRequest))]
[JsonSerializable(typeof(OpenAiImageGenerationResponse))]
[JsonSerializable(typeof(OpenAiImageDataDto))]
[JsonSerializable(typeof(List<OpenAiImageDataDto>))]
[JsonSerializable(typeof(OpenAiVideoGenerationRequest))]
[JsonSerializable(typeof(OpenAiVideoGenerationResponse))]
[JsonSerializable(typeof(OpenAiEmbeddingRequest))]
[JsonSerializable(typeof(OpenAiEmbeddingResponse))]
[JsonSerializable(typeof(OpenAiEmbeddingDataDto))]
[JsonSerializable(typeof(List<OpenAiEmbeddingDataDto>))]
[JsonSerializable(typeof(OpenAiEmbeddingUsageDto))]
[JsonSerializable(typeof(MediaCapabilitiesResponse))]
[JsonSerializable(typeof(MediaDeviceCapabilityDto))]
[JsonSerializable(typeof(MediaLoadedEnginesDto))]
[JsonSerializable(typeof(List<int>))]
[JsonSerializable(typeof(float[]))]
[JsonSerializable(typeof(ClusterRouterConfig))]
[JsonSerializable(typeof(ModelNodeConfig))]
[JsonSerializable(typeof(List<ModelNodeConfig>))]
[JsonSerializable(typeof(ModelNodeCapabilities))]
[JsonSerializable(typeof(RoutingRuleConfig))]
[JsonSerializable(typeof(List<RoutingRuleConfig>))]
[JsonSerializable(typeof(ClusterRouterStatusResponse))]
[JsonSerializable(typeof(ClusterNodeStatusDto))]
[JsonSerializable(typeof(List<ClusterNodeStatusDto>))]
[JsonSerializable(typeof(RoutingExplainResponse))]
[JsonSerializable(typeof(RoutingCandidateDto))]
[JsonSerializable(typeof(List<RoutingCandidateDto>))]
[JsonSerializable(typeof(SaguaroSpeculationConfig))]
[JsonSerializable(typeof(Tq3DisaggregationConfig))]
[JsonSerializable(typeof(SaguaroStatusDto))]
[JsonSerializable(typeof(Tq3DisaggregationStatusDto))]
[JsonSerializable(typeof(Tq3DisaggregationExplainDto))]
public partial class ServeJsonContext : JsonSerializerContext
{
}
