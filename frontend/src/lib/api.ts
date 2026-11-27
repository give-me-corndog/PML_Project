// Typed client for the FastAPI service in api/main.py (feature/api-linearboost branch).

export type ModelId = 'xgboost' | 'adaboost' | 'rf' | 'linearboost' | 'ensemble'
export type StageId = 1 | 2 | 3
export type Label = 'Dropout' | 'Graduate'
export type Features = Record<string, number>

export interface Option { value: number; label: string }
export interface Feature {
  name: string
  type: 'categorical' | 'binary' | 'numeric'
  default: number
  options?: Option[]
  min?: number
  max?: number
  integer?: boolean
}
export interface StageSchema { stage: StageId; name: string; models: ModelId[]; features: Feature[] }

export interface Health { status: string; models_loaded: number; results_loaded: boolean }

export interface Contribution { feature: string; value: number }
export interface PredictResponse {
  stage: StageId
  model: ModelId
  p_dropout: number
  label: Label
  contributions: Contribution[]
  others: Partial<Record<ModelId, number>>
}

export interface WhatIfChange { change: string; p_before: number; p_after: number; flips: boolean }
export interface WhatIfResponse { stage: StageId; model: ModelId; p_before: number; changes: WhatIfChange[] }

export interface BatchResult { row: number; p_dropout: number | null; label: Label | null; error: string | null }
export interface BatchResponse { stage: StageId; model: ModelId; results: BatchResult[] }

export type StudentFilter = 'all' | 'misclassified' | 'disagree'
export interface StudentSummary {
  row: number
  y_true: Label
  p_dropout: number
  label: Label
  correct: boolean
  p_by_model: Record<ModelId, number>
}
export interface StudentsResponse { stage: StageId; model: ModelId; filter: StudentFilter; total: number; items: StudentSummary[] }
export interface StudentDetail {
  row: number
  stage: StageId
  in_test_set: boolean
  y_true: Label
  features: Features
  p_by_model: Record<ModelId, number>
}

export interface ModelMetrics {
  f1_dropout: number
  precision: number
  recall: number
  accuracy: number
  roc_auc: number
  confusion_matrix: { labels: Label[]; matrix: number[][] }
  cv_f1_mean: number | null
  cv_f1_std: number | null
}
export interface MetricsResponse {
  meta: {
    generated_at: string
    split: { test_size: number; random_state: number; stratified: boolean }
    cv: { k: number; seed: number; metric: string; note?: string }
    stages: Record<string, string>
    models: Record<string, string>
  }
  stages: Record<string, Partial<Record<ModelId, ModelMetrics>>>
}

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

function detailMessage(detail: unknown): string | null {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map(d => (d && typeof d === 'object' && 'msg' in d ? String(d.msg).replace(/^Value error, /, '') : String(d)))
      .join('; ')
  }
  return null
}

const schemaCache = new Map<string, Promise<StageSchema>>()

export function createApi(rawBase: string) {
  const base = rawBase.trim().replace(/\/+$/, '')

  async function request<T>(path: string, body?: unknown): Promise<T> {
    let res: Response
    try {
      res = await fetch(base + path, body === undefined ? undefined : {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
    } catch {
      throw new ApiError(`Cannot reach the API at ${base}. Start it with: uvicorn api.main:app`, 0)
    }
    const data: unknown = await res.json().catch(() => null)
    if (!res.ok) {
      const detail = data && typeof data === 'object' && 'detail' in data ? detailMessage(data.detail) : null
      throw new ApiError(detail || `Request failed (${res.status})`, res.status)
    }
    return data as T
  }

  return {
    base,
    health: () => request<Health>('/health'),
    schema(stage: StageId) {
      const key = `${base}|${stage}`
      let p = schemaCache.get(key)
      if (!p) {
        p = request<StageSchema>(`/schema/${stage}`)
        p.catch(() => schemaCache.delete(key))
        schemaCache.set(key, p)
      }
      return p
    },
    predict: (stage: StageId, model: ModelId, features: Features) =>
      request<PredictResponse>('/predict', { stage, model, features }),
    whatif: (stage: StageId, model: ModelId, features: Features) =>
      request<WhatIfResponse>('/whatif', { stage, model, features }),
    predictBatch: (stage: StageId, model: ModelId, rows: Record<string, number | null>[]) =>
      request<BatchResponse>('/predict_batch', { stage, model, rows }),
    students(q: { stage: StageId; model: ModelId; filter: StudentFilter; sort: 'risk' | 'row'; limit: number; offset: number }) {
      const qs = new URLSearchParams(Object.entries(q).map(([k, v]) => [k, String(v)]))
      return request<StudentsResponse>(`/students?${qs}`)
    },
    student: (row: number, stage: StageId) => request<StudentDetail>(`/students/${row}?stage=${stage}`),
    metrics: () => request<MetricsResponse>('/metrics'),
  }
}

export type Api = ReturnType<typeof createApi>
