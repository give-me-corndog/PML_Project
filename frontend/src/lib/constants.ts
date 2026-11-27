import type { ModelId, StageId } from './api'

export interface ModelInfo { id: ModelId; name: string; dir?: string; file?: string; note: string }
export const MODELS: ModelInfo[] = [
  { id: 'xgboost', name: 'XGBoost', dir: 'XGBoost_Models', file: 'xgboost', note: 'Gradient-boosted trees, from scratch' },
  { id: 'adaboost', name: 'AdaBoost', dir: 'AdaBoost_Models', file: 'adaboost', note: 'Boosted categorical-aware trees' },
  { id: 'rf', name: 'Random Forest', dir: 'RandomForest_Models', file: 'randomforest', note: 'Bagged decision trees' },
  { id: 'linearboost', name: 'LinearBoost', dir: 'LinearBoost_Models', file: 'linearboost', note: 'AdaBoost over SEFR linear learners' },
  { id: 'ensemble', name: 'Ensemble', note: 'Equal-weight average of the four' },
]
export const BASE_MODELS: ModelId[] = ['xgboost', 'adaboost', 'rf', 'linearboost']

export interface StageInfo { id: StageId; name: string; suffix: string; note: string }
export const STAGES: StageInfo[] = [
  { id: 1, name: '1st semester', suffix: '1stsem', note: 'Enrolment data only' },
  { id: 2, name: '2nd semester', suffix: '2ndsem', note: 'Adds 1st-semester results' },
  { id: 3, name: '3rd semester onwards', suffix: '3rdsem', note: 'Adds 1st and 2nd-semester results' },
]

export const pct = (p: number) => `${(p * 100).toFixed(1)}%`

export const modelName = (id: string) => MODELS.find(m => m.id === id)?.name ?? id
export const stageName = (id: StageId) => STAGES[id - 1].name

export function modelPath(model: ModelId, stage: StageId) {
  const m = MODELS.find(x => x.id === model)
  if (!m?.dir) return 'Average of the four models for this semester'
  return `Models/${m.dir}/${m.file}_${STAGES[stage - 1].suffix}.joblib`
}

/** Features the what-if editor exposes: things a student or the university could plausibly change. */
export const LEVERS = [
  'Tuition fees up to date',
  'Scholarship holder',
  'Debtor',
  'Curricular units 1st sem (approved)',
  'Curricular units 1st sem (grade)',
  'Curricular units 2nd sem (approved)',
  'Curricular units 2nd sem (grade)',
]

/** Models whose contributions are "change in P(dropout) when reset to the training median/mode". */
export const RESET_EXPLAINED: ModelId[] = ['rf', 'xgboost', 'ensemble']

/** Chart colour per model: fixed by entity (never by rank). Base models get validated hues; the ensemble is neutral + dashed. */
export const SERIES_COLOR: Record<ModelId, string> = {
  xgboost: 'var(--series-1)',
  adaboost: 'var(--series-2)',
  rf: 'var(--series-3)',
  linearboost: 'var(--series-4)',
  ensemble: 'var(--series-ensemble)',
}
/** Secondary encoding so identity never rests on colour alone. */
export const SERIES_SHAPE: Record<ModelId, 'circle' | 'square' | 'diamond' | 'triangle' | 'ring'> = {
  xgboost: 'circle',
  adaboost: 'square',
  rf: 'diamond',
  linearboost: 'triangle',
  ensemble: 'ring',
}
