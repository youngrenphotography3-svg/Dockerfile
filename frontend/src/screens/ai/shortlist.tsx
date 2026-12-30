/**
 * The Alphas a *What to submit* reply is about. Drawn from the backend's own list, never read
 * out of the model's words, so the figures here are the ones to act on.
 */

import { Link } from '@tanstack/react-router'
import { fmt } from '@/lib/format'
import { OpenInBrain, RecheckButton } from '@/screens/pool/shared'
import { Badge, LINK, Notice } from '@/ui/kit'
import type { Shortlist, ShortlistAlpha } from './api'

const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })

export function ShortlistView({ list }: { list: Shortlist }) {
  return (
    <div className="flex flex-col gap-3 rounded-md border border-hairline bg-surface-1 p-3">
      <p className="text-body-compact text-pretty text-ink-subtle">
        {list.title} · read {when(list.asOf)}
        {list.closesAt && ` · closes ${when(list.closesAt)}`}
        {list.boardAlphas != null &&
          ` · BRAIN's board counts ${fmt.int(list.boardAlphas)} of yours, and can lag`}
      </p>
      <Group title="Ready to submit" alphas={list.ready} numbered />
      <Group title="Check on BRAIN first" alphas={list.toCheck} />
      {list.toCheck.length > 0 && (
        <Notice tone="warn" title="Not recommendations yet">
          Nothing has refused these, but BRAIN has not finished checking them. Press Re-check, then
          ask again. BRAIN limits these checks per hour.
        </Notice>
      )}
    </div>
  )
}

function Group({
  title,
  alphas,
  numbered,
}: {
  title: string
  alphas: ShortlistAlpha[]
  numbered?: boolean
}) {
  if (alphas.length === 0) return null
  return (
    <section className="flex flex-col gap-2" aria-label={title}>
      <h3 className="font-semibold text-body text-ink">{title}</h3>
      <ul className="flex flex-col gap-2">
        {alphas.map((a, i) => (
          <li
            key={a.alphaId}
            className="flex flex-col gap-1.5 border-t border-hairline-subtle pt-2 text-body-compact"
          >
            <div className="flex flex-wrap items-center gap-2">
              {numbered && <Badge tone="profit">#{i + 1}</Badge>}
              <Link
                to="/alpha/$alphaId"
                params={{ alphaId: a.alphaId }}
                className={`num font-semibold ${LINK}`}
              >
                {a.alphaId}
              </Link>
              <span className="num text-ink-subtle">
                {[a.region, a.universe].filter(Boolean).join(' · ')}
              </span>
              {a.themeMultiplier != null && a.themeMultiplier > 1 && (
                <Badge tone="profit">Theme {fmt.ratio(a.themeMultiplier)}x</Badge>
              )}
              {a.competitions.map((c) => (
                <Badge key={c} tone="outline">
                  {c}
                </Badge>
              ))}
            </div>
            <p className="num text-ink-muted">
              Sharpe {fmt.ratio(a.sharpe)} · Fitness {fmt.ratio(a.fitness)} · Returns{' '}
              {fmt.pct(a.returns)} · Turnover {fmt.pct(a.turnover)} · Prod corr{' '}
              {a.prodCorrelation == null ? 'not read' : fmt.ratio(a.prodCorrelation)} ·{' '}
              {fmt.int(a.operators)} operators, {fmt.int(a.fields)} fields
            </p>
            {a.cautions.length > 0 && (
              <ul className="text-status-warning">
                {a.cautions.map((c) => (
                  <li key={c}>! {c}</li>
                ))}
              </ul>
            )}
            <div className="flex flex-wrap gap-2">
              <OpenInBrain url={a.brainUrl} />
              {!numbered && <RecheckButton alphaId={a.alphaId} />}
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}
