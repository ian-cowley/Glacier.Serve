namespace Glacier.Serve.Serialization;

using System.Collections.Generic;
using System.Text.Json;
using System.Text.Json.Serialization;

#region TF Serving v1 DTOs

public sealed class TfModelStatusResponse
{
    [JsonPropertyName("model_version_status")]
    public List<TfModelVersionStatus> ModelVersionStatus { get; set; } = [];
}

public sealed class TfModelVersionStatus
{
    [JsonPropertyName("version")]
    public string Version { get; set; } = string.Empty;

    [JsonPropertyName("state")]
    public string State { get; set; } = string.Empty;

    [JsonPropertyName("status")]
    public TfStatusDetail Status { get; set; } = new();
}

public sealed class TfStatusDetail
{
    [JsonPropertyName("error_code")]
    public string ErrorCode { get; set; } = "OK";

    [JsonPropertyName("error_message")]
    public string ErrorMessage { get; set; } = string.Empty;
}

public sealed class TfModelMetadataResponse
{
    [JsonPropertyName("model_spec")]
    public TfModelSpec ModelSpec { get; set; } = new();

    [JsonPropertyName("metadata")]
    public TfMetadataContainer Metadata { get; set; } = new();
}

public sealed class TfModelSpec
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("signature_name")]
    public string SignatureName { get; set; } = "serving_default";

    [JsonPropertyName("version")]
    public string Version { get; set; } = string.Empty;
}

public sealed class TfMetadataContainer
{
    [JsonPropertyName("signature_def")]
    public TfSignatureDefMap SignatureDef { get; set; } = new();
}

public sealed class TfSignatureDefMap
{
    [JsonPropertyName("signature_def")]
    public Dictionary<string, TfSignatureDefEntry> SignatureDef { get; set; } = new();
}

public sealed class TfSignatureDefEntry
{
    [JsonPropertyName("inputs")]
    public Dictionary<string, TfTensorInfo> Inputs { get; set; } = new();

    [JsonPropertyName("outputs")]
    public Dictionary<string, TfTensorInfo> Outputs { get; set; } = new();

    [JsonPropertyName("method_name")]
    public string MethodName { get; set; } = "tensorflow/serving/predict";
}

public sealed class TfTensorInfo
{
    [JsonPropertyName("dtype")]
    public string DType { get; set; } = "DT_FLOAT";

    [JsonPropertyName("tensor_shape")]
    public TfTensorShape TensorShape { get; set; } = new();

    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;
}

public sealed class TfTensorShape
{
    [JsonPropertyName("dim")]
    public List<TfTensorShapeDim> Dim { get; set; } = [];

    [JsonPropertyName("unknown_rank")]
    public bool UnknownRank { get; set; }
}

public sealed class TfTensorShapeDim
{
    [JsonPropertyName("size")]
    public string Size { get; set; } = "-1";
}

public sealed class TfPredictRequest
{
    [JsonPropertyName("signature_name")]
    public string? SignatureName { get; set; }

    [JsonPropertyName("instances")]
    public JsonElement? Instances { get; set; }

    [JsonPropertyName("inputs")]
    public JsonElement? Inputs { get; set; }
}

#endregion

#region KServe v2 DTOs

public sealed class KServeServerLiveResponse
{
    [JsonPropertyName("live")]
    public bool Live { get; set; }
}

public sealed class KServeServerReadyResponse
{
    [JsonPropertyName("ready")]
    public bool Ready { get; set; }
}

public sealed class KServeModelReadyResponse
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("ready")]
    public bool Ready { get; set; }
}

public sealed class KServeModelMetadataResponse
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("versions")]
    public List<string> Versions { get; set; } = [];

    [JsonPropertyName("platform")]
    public string Platform { get; set; } = "glacier";

    [JsonPropertyName("inputs")]
    public List<KServeTensorMetadata> Inputs { get; set; } = [];

    [JsonPropertyName("outputs")]
    public List<KServeTensorMetadata> Outputs { get; set; } = [];
}

public sealed class KServeTensorMetadata
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("datatype")]
    public string DataType { get; set; } = "FP32";

    [JsonPropertyName("shape")]
    public int[] Shape { get; set; } = [];
}

public sealed class KServeInferRequest
{
    [JsonPropertyName("id")]
    public string? Id { get; set; }

    [JsonPropertyName("parameters")]
    public Dictionary<string, JsonElement>? Parameters { get; set; }

    [JsonPropertyName("inputs")]
    public List<KServeInferInput> Inputs { get; set; } = [];

    [JsonPropertyName("outputs")]
    public List<KServeInferRequestedOutput>? Outputs { get; set; }
}

public sealed class KServeInferInput
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("shape")]
    public int[] Shape { get; set; } = [];

    [JsonPropertyName("datatype")]
    public string DataType { get; set; } = "FP32";

    [JsonPropertyName("parameters")]
    public Dictionary<string, JsonElement>? Parameters { get; set; }

    [JsonPropertyName("data")]
    public JsonElement? Data { get; set; }
}

public sealed class KServeInferRequestedOutput
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("parameters")]
    public Dictionary<string, JsonElement>? Parameters { get; set; }
}

public sealed class KServeErrorResponse
{
    [JsonPropertyName("error")]
    public string Error { get; set; } = string.Empty;
}

#endregion

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(TfModelStatusResponse))]
[JsonSerializable(typeof(TfModelVersionStatus))]
[JsonSerializable(typeof(TfStatusDetail))]
[JsonSerializable(typeof(TfModelMetadataResponse))]
[JsonSerializable(typeof(TfModelSpec))]
[JsonSerializable(typeof(TfMetadataContainer))]
[JsonSerializable(typeof(TfSignatureDefMap))]
[JsonSerializable(typeof(TfSignatureDefEntry))]
[JsonSerializable(typeof(TfTensorInfo))]
[JsonSerializable(typeof(TfTensorShape))]
[JsonSerializable(typeof(TfTensorShapeDim))]
[JsonSerializable(typeof(TfPredictRequest))]
[JsonSerializable(typeof(KServeServerLiveResponse))]
[JsonSerializable(typeof(KServeServerReadyResponse))]
[JsonSerializable(typeof(KServeModelReadyResponse))]
[JsonSerializable(typeof(KServeModelMetadataResponse))]
[JsonSerializable(typeof(KServeTensorMetadata))]
[JsonSerializable(typeof(KServeInferRequest))]
[JsonSerializable(typeof(KServeInferInput))]
[JsonSerializable(typeof(KServeInferRequestedOutput))]
[JsonSerializable(typeof(KServeErrorResponse))]
public partial class ModelServeJsonContext : JsonSerializerContext
{
}
