// Display names and tooltip text for every model feature.
// Keys are the API feature names, which come straight from the UCI dataset columns and must not change
// (the saved models and uploaded CSVs depend on them, including the dataset's own "Nacionality" spelling).
// Descriptions follow the UCI "Predict Students' Dropout and Academic Success" (id 697) variable docs.

interface FeatureInfo { label?: string; help: string }

const sem = (n: '1st' | '2nd') => ({
  credited: { help: `Curricular units (courses) from the ${n} semester that were credited, e.g. recognised from earlier studies, rather than taken.` },
  enrolled: { help: `Number of curricular units (courses) the student enrolled in during the ${n} semester.` },
  evaluations: { help: `Number of exams and other assessments the student sat across their ${n}-semester units.` },
  approved: { help: `Number of ${n}-semester curricular units the student passed.` },
  grade: { help: `Average grade in the ${n} semester on Portugal's 0–20 scale (10 is a pass). 0 means no graded units.` },
  without: { help: `Number of ${n}-semester units the student was enrolled in but never sat an assessment for.` },
})

const s1 = sem('1st')
const s2 = sem('2nd')

const INFO: Record<string, FeatureInfo> = {
  'Marital status': { help: 'The student\'s marital status at enrolment.' },
  'Application mode': { help: 'The route the student was admitted through, e.g. the general national contest, a special quota, a transfer or the over-23 entry route.' },
  'Application order': { help: 'Where this course ranked in the student\'s list of applications, from 0 (first choice) to 9 (last choice).' },
  'Course': { help: 'The degree programme the student is enrolled in.' },
  'Daytime/evening attendance': { help: 'Whether the student attends daytime or evening classes.' },
  'Previous qualification': { help: 'The highest qualification the student held before enrolling.' },
  'Previous qualification (grade)': { help: 'Grade of the previous qualification, on a 0–200 scale.' },
  'Nacionality': { label: 'Nationality', help: 'The student\'s nationality.' },
  "Mother's qualification": { help: 'The highest level of education the student\'s mother completed.' },
  "Father's qualification": { help: 'The highest level of education the student\'s father completed.' },
  "Mother's occupation": { help: 'The mother\'s occupation, grouped by the Portuguese classification of occupations.' },
  "Father's occupation": { help: 'The father\'s occupation, grouped by the Portuguese classification of occupations.' },
  'Admission grade': { help: 'The student\'s admission score for this course, on a 0–200 scale.' },
  'Displaced': { help: 'Whether the student moved away from home to attend (lives outside their home area).' },
  'Educational special needs': { help: 'Whether the student has recorded special educational needs.' },
  'Debtor': { help: 'Whether the student owes money to the institution.' },
  'Tuition fees up to date': { help: 'Whether the student\'s tuition payments are up to date. One of the strongest dropout signals.' },
  'Gender': { help: 'The student\'s gender as recorded in the dataset.' },
  'Scholarship holder': { help: 'Whether the student receives a scholarship.' },
  'Age at enrollment': { label: 'Age at enrolment', help: 'The student\'s age in years when they enrolled.' },
  'International': { help: 'Whether the student is an international student.' },
  'Curricular units 1st sem (credited)': s1.credited,
  'Curricular units 1st sem (enrolled)': s1.enrolled,
  'Curricular units 1st sem (evaluations)': s1.evaluations,
  'Curricular units 1st sem (approved)': s1.approved,
  'Curricular units 1st sem (grade)': s1.grade,
  'Curricular units 1st sem (without evaluations)': s1.without,
  'Curricular units 2nd sem (credited)': s2.credited,
  'Curricular units 2nd sem (enrolled)': s2.enrolled,
  'Curricular units 2nd sem (evaluations)': s2.evaluations,
  'Curricular units 2nd sem (approved)': s2.approved,
  'Curricular units 2nd sem (grade)': s2.grade,
  'Curricular units 2nd sem (without evaluations)': s2.without,
  'Unemployment rate': { help: 'Portugal\'s unemployment rate (%) in the year the student enrolled.' },
  'Inflation rate': { help: 'Portugal\'s inflation rate (%) in the year the student enrolled.' },
  'GDP': { help: 'Portugal\'s GDP growth (%) in the year the student enrolled.' },
}

/** Human-facing name for an API feature (fixes the dataset's spelling where needed). */
export const featureLabel = (name: string) => INFO[name]?.label ?? name

/** One-sentence explanation of what the feature measures, for tooltips. */
export const featureHelp = (name: string) => INFO[name]?.help
