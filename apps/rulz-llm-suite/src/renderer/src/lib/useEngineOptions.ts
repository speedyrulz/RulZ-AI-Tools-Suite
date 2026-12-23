import { useEffect, useState } from 'react'
import type { EngineOptionSupport } from '@shared/types'
import { useApp } from '../stores/app'
import { invoke } from './api'

/** The build's answer, read when the form opens and again when the engine changes (as FastResumeSection does). Null until read. */
export function useEngineOptions(): EngineOptionSupport | null {
  const enginePath = useApp((s) => s.engine?.exePath)
  const engineVersion = useApp((s) => s.engine?.version)
  const [support, setSupport] = useState<EngineOptionSupport | null>(null)
  useEffect(() => {
    let live = true
    invoke('engine:options').then(
      (s) => live && setSupport(s),
      () => live && setSupport(null)
    )
    return () => {
      live = false
    }
  }, [enginePath, engineVersion])
  return support
}
