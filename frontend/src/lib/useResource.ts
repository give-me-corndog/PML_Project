import { useEffect, useEffectEvent, useState } from 'react'

interface State<T> { key: string | null; data?: T; error?: string }

/**
 * Loads `load()` whenever `key` changes (null = don't load). Results for a stale key are dropped,
 * and loading is derived from the key, so no state is set synchronously inside the effect.
 */
export function useResource<T>(key: string | null, load: () => Promise<T>) {
  const [state, setState] = useState<State<T>>({ key: null })
  const run = useEffectEvent(load)

  useEffect(() => {
    if (key === null) return
    let live = true
    run().then(
      data => { if (live) setState({ key, data }) },
      (e: unknown) => { if (live) setState({ key, error: e instanceof Error ? e.message : String(e) }) },
    )
    return () => { live = false }
  }, [key])

  const current = state.key === key
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : undefined,
    loading: key !== null && !current,
  }
}

export function readStored(key: string, fallback: string) {
  try { return localStorage.getItem(key) ?? fallback } catch { return fallback }
}
export function writeStored(key: string, value: string) {
  try { localStorage.setItem(key, value) } catch { /* storage unavailable: keep in memory only */ }
}
