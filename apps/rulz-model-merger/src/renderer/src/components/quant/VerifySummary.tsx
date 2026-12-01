import { Info } from 'lucide-react'
import type { QuantVerifyResult } from '@shared/quant'
import { verifyHasLpips, verifySummaryRows } from '../../lib/quantVerify'

/** The numbers of a finished verification: one row per model (Original, all-int8 if built, Target). */
export function VerifySummaryTable({ result }: { result: QuantVerifyResult }) {
  const rows = verifySummaryRows(result)
  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px] border-collapse text-[13px] tabular-nums">
          <thead>
            <tr className="border-b border-border text-left text-xs text-faint">
              <th scope="col" className="py-1.5 pr-3 font-medium">
                Model
              </th>
              <th scope="col" className="px-3 py-1.5 text-right font-medium">
                File size
              </th>
              <th scope="col" className="px-3 py-1.5 text-right font-medium">
                Step time
              </th>
              <th scope="col" className="px-3 py-1.5 text-right font-medium">
                Sampling VRAM
              </th>
              <th scope="col" className="px-3 py-1.5 text-right font-medium">
                Mean SSIM
              </th>
              <th scope="col" className="py-1.5 pl-3 text-right font-medium">
                Mean LPIPS
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className="border-b border-border last:border-b-0">
                <th scope="row" className="py-1.5 pr-3 text-left font-medium">
                  {r.name}
                  {r.label && r.label !== r.name && <span className="block text-xs font-normal break-all text-faint">{r.label}</span>}
                </th>
                <td className="px-3 py-1.5 text-right">{r.size}</td>
                <td className="px-3 py-1.5 text-right">{r.stepTime}</td>
                <td className="px-3 py-1.5 text-right">{r.vram}</td>
                <td className="px-3 py-1.5 text-right">{r.ssim}</td>
                <td className="py-1.5 pl-3 text-right">{r.lpips}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-faint">SSIM 1.0 and LPIPS 0 mean the image is identical to the original&apos;s. A dash means the number was not measured.</p>
      {!verifyHasLpips(result) && <p className="text-xs text-faint">There are no LPIPS numbers: the lpips package was not installed for this run.</p>}
      {result.notes.map((n, i) => (
        <p key={i} className="flex items-start gap-1.5 text-[13px] break-words text-muted">
          <Info size={14} className="mt-0.5 shrink-0" />
          {n}
        </p>
      ))}
    </div>
  )
}
