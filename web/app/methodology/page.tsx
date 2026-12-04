import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { PageHead } from '@/components/ui/page-head';

export const metadata: Metadata = {
  title: 'Methodology',
  description: 'How BILLIONS finds outliers, tests each stock, and measures lead-lag, in plain language, with the limits of the data.',
  alternates: { canonical: '/methodology' },
};

const SECTIONS = [
  { id: 'outliers', title: 'How outliers are found' },
  { id: 'analysis', title: 'How a stock is analyzed' },
  { id: 'validation', title: 'How the models are checked' },
  { id: 'quant', title: 'How the Quant page works' },
  { id: 'lead-lag', title: 'How lead-lag is measured' },
  { id: 'slow-bad-news', title: 'How slow bad news is tested' },
  { id: 'limits', title: 'Limits of the data' },
];

function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="flex flex-col gap-xs border-t border-hairline pt-md">
      <span className="stripe" />
      <h2 id={`${id}-title`} className="text-display-lg">
        {title}
      </h2>
      <div className="flex max-w-prose flex-col gap-xs text-body-md [&_strong]:font-semibold [&_strong]:text-ink">{children}</div>
    </section>
  );
}

function Term({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="border-l-2 border-hairline pl-xs transition-colors duration-300 hover:border-primary">
      <dt className="text-title-sm text-ink">{name}</dt>
      <dd>{children}</dd>
    </div>
  );
}

export default function MethodologyPage() {
  return (
    <article className="flex flex-col gap-lg">
      <PageHead eyebrow="Methodology" title="What the numbers mean">
        <p className="max-w-prose text-title-sm text-body">
          BILLIONS measures how unusual a stock&apos;s recent move is, then tests whether its past returns show any edge.
          It describes data. It doesn&apos;t tell you what to do.
        </p>
        <nav aria-label="On this page" className="grid grid-cols-1 gap-px border border-hairline bg-hairline mt-xs text-nav uppercase sm:grid-cols-2 lg:grid-cols-3">
          {SECTIONS.map((s, i) => (
            <a
              key={s.id}
              href={`#${s.id}`}
              className="group flex min-h-xl items-center gap-xs bg-canvas px-xs text-body transition-colors duration-300 hover:bg-black hover:text-ink"
            >
              <span aria-hidden className="tabular text-muted transition-colors duration-300 group-hover:text-primary">
                {String(i + 1).padStart(2, '0')}
              </span>
              {s.title}
            </a>
          ))}
        </nav>
      </PageHead>

      <Section id="outliers" title="How outliers are found">
        <p>
          The scan starts from every common stock listed on NASDAQ, about 4,000 names. It keeps stocks that trade at least a
          set dollar amount a day (the median of the last 20 sessions) and cost at least $3. Then it keeps the 1,000 most
          traded.
        </p>
        <p>Each strategy compares two windows, counted in trading days:</p>
        <dl className="flex flex-col gap-xs">
          <Term name="Scalp">1 week (5 days) and 1 month (21 days). Liquidity floor $25M a day.</Term>
          <Term name="Swing">1 month (21 days) and 3 months (63 days). Liquidity floor $15M a day.</Term>
          <Term name="Long-term">6 months (126 days) and 1 year (252 days). Liquidity floor $50M a day.</Term>
        </dl>
        <p>
          For each window, every stock&apos;s return is turned into a <strong>z-score</strong>: how many standard deviations
          it sits from the average stock. A stock is an <strong>outlier</strong> when either z-score is above 2 or below −2.
        </p>
        <p>
          The <strong>score</strong> is the distance from the center of the group on both windows together: √(z₁² + z₂²).
          A higher score means a more unusual move. <strong>Direction</strong> is up or down from the window that crossed
          the line, or mixed when the two windows disagree.
        </p>
        <p>
          The scan runs every 30 minutes while the market is open and once after the close. The page checks for new data
          every 5 minutes.
        </p>
      </Section>

      <Section id="analysis" title="How a stock is analyzed">
        <p>
          The analysis uses about two years of daily closing prices. Returns are <strong>log returns</strong>, ln(today ÷
          yesterday). They add up over time and treat up and down moves the same way.
        </p>
        <dl className="flex flex-col gap-xs">
          <Term name="Expected value (EV)">
            The average result of following the sign of a forecast for one day: the win rate times the average win, minus the
            loss rate times the average loss. Positive EV is the minimum for any edge.
          </Term>
          <Term name="Sharpe ratio">
            Average daily return divided by its standard deviation, scaled to a year (× √252). It measures return per unit of
            risk.
          </Term>
          <Term name="Regime (AR(1))">
            A one-line model, next return = w × today&apos;s return + b. If w is below zero, moves tend to reverse
            (<strong>mean reversion</strong>). If w is above zero, moves tend to continue (<strong>momentum</strong>).
          </Term>
          <Term name="Models">
            Four forecasts of the next day&apos;s return: the AR(1) line, a small decision-tree model (XGBoost, depth 3) on
            weekday and recent-direction features, an online model that updates one day at a time
            (Passive-Aggressive), and a <strong>stacked</strong> model that blends the others with non-negative weights.
          </Term>
          <Term name="Signal strength">
            The stacked forecast for the next day, divided by one tenth of the stock&apos;s typical daily move, then passed
            through tanh. It runs from −1 to +1. A forecast worth a tenth of a normal day&apos;s move scores 0.76. Below 0.15
            either way counts as neutral.
          </Term>
          <Term name="Cost check">
            Every trade pays a round-trip cost (spread plus fees). The page compares the average size of the stacked
            forecast, per day, with an assumed cost of 10 basis points (0.10%). You can change the cost. If the forecast move
            is smaller than the cost, any edge is used up by trading costs.
          </Term>
        </dl>
        <p>
          <strong>No look-ahead.</strong> Every feature for day t uses data up to day t−1 only. Rolling averages are shifted
          by one day before they are computed. A unit test checks this.
        </p>
      </Section>

      <Section id="validation" title="How the models are checked">
        <ul className="flex list-disc flex-col gap-xxs pl-sm">
          <li>
            <strong>Time-ordered split.</strong> The oldest 75% of days train the models. The newest 25% test them. The days
            are never shuffled.
          </li>
          <li>
            <strong>Walk-forward.</strong> The models are re-fit many times, once with a growing (expanding) window and once
            with a fixed-length (rolling) window. Each fit is tested only on the days that come after it.
          </li>
          <li>
            <strong>Random baseline.</strong> The model&apos;s test return is compared with 1,000 strategies that pick up or
            down at random. If the model doesn&apos;t beat most of them, the page says there is no edge.
          </li>
          <li>
            <strong>Out-of-sample first.</strong> Headline numbers come from the test days only. Anything measured on the
            training days is labeled in-sample.
          </li>
        </ul>
      </Section>

      <Section id="quant" title="How the Quant page works">
        <ul className="flex list-disc flex-col gap-xxs pl-sm">
          <li>
            <strong>Any interval.</strong> The same models run on 1-minute, 1-hour, 4-hour or daily bars. Intraday bars use the
            time of the session in place of the weekday. The 1-minute strategy holds nothing overnight.
          </li>
          <li>
            <strong>Sizing.</strong> Position = tanh(forecast ÷ (0.1 × a typical bar&apos;s move)), a share of your maximum from
            −1 (fully short) to +1 (fully long). Each change in position pays half a round-trip cost.
          </li>
          <li>
            <strong>Checks.</strong> The action is flat unless the model beats 95% of random strategies, holds up in
            walk-forward, makes money after costs, still makes money when you act one bar late, has at least 100 scored live
            signals that aren&apos;t failing, and has a clear lean.
          </li>
          <li>
            <strong>Timing.</strong> The backtest scores each signal from the close of the bar it was made on. No one can trade
            at that price, so a second check acts on every signal one bar late, after costs. Both must make money.
          </li>
          <li>
            <strong>Is it working?</strong> Every signal is saved when its bar closes and scored when the next bar closes. The
            live hit rate is compared with the range the backtest predicts for that many signals. Below that range, the page
            says &ldquo;Not working&rdquo;. Before 100 scored signals it says it&apos;s too early to tell, and the action stays
            flat. With 20 signals, luck alone can land anywhere from about 28% to 72% right. With 100, it stays within about 40%
            to 60%.
          </li>
        </ul>
      </Section>

      <Section id="lead-lag" title="How lead-lag is measured">
        <p>
          Lead-lag asks whether one stock or ETF tends to move first and another follows. It uses minute bars from Polygon or
          Alpaca, over the last 60 trading days by default. Each day is handled on its own, so no result crosses the overnight gap.
        </p>
        <dl className="flex flex-col gap-xs">
          <Term name="Leader and lag">
            We compare the leader&apos;s return in each minute with the follower&apos;s return 1, 2, 3, or more minutes later
            (cross-correlation). The lag is where that match is strongest, if it clears the noise level. A lag of one bar can also
            come from stale prices on a thin feed, so we treat it as a warning, not proof.
          </Term>
          <Term name="Lead strength">
            The average correlation when the leader comes first, minus the average when the follower comes first. Above zero means
            the leader&apos;s moves tend to come first.
          </Term>
          <Term name="Direction hit rate">
            An event is each time the leader moves at least the threshold (0.3% by default) within the lookback. A hit is when the
            follower moves the same way by the end of the max wait. Events never overlap. It counts direction from the bar the
            leader moved, before any cost, so it isn&apos;t profit.
          </Term>
          <Term name="In sample and out of sample">
            Which ticker leads is decided on the oldest 70% of days. The newest 30% then test it. If the other ticker leads on the
            newest days, the direction flipped, and the pair can&apos;t be trusted.
          </Term>
          <Term name="P-value and correction">
            The p-value is the chance that coin flips would match at least this many directions on the newest days. A scan tests
            about 45 pairs, so a few look significant by luck. We correct across every pair in the same run with the
            Benjamini-Hochberg method at q = 0.10. Among the pairs that pass, about 1 in 10 or fewer is expected to be luck.
          </Term>
          <Term name="Net per trade, one bar late">
            We replay the paper bot&apos;s own rules on the bars. We skip the event if the follower already moved 0.1%. We enter
            one bar after the signal, because you can&apos;t trade on the bar the research saw. We exit at a 0.3% take profit, a
            0.2% stop loss, or the max wait. Then we subtract the round-trip cost: the live IEX spread when we have quotes, else
            0.10%. The 95% interval is the range the true average per trade most likely sits in.
          </Term>
          <Term name="Verdict">
            Every pair gets one of three verdicts. <strong>Too early to tell</strong> means fewer than 30 events, or fewer than 30
            paper trades on the newest days. <strong>Not significant after costs</strong> means at least one check failed: the
            direction flipped, the lag is one bar or missing, the 95% interval includes zero, or the pair doesn&apos;t pass the
            correction. <strong>Paper test only</strong> means every check passed. Only then does the guide link to the Bot page,
            and only for paper trades. A pair you analyze on its own isn&apos;t part of a scan run, so it can&apos;t be
            corrected and never gets Paper test only. The verdict replaces the older Strong and Moderate labels, which
            didn&apos;t count costs, the entry delay, or the many pairs tested.
          </Term>
        </dl>
        <p>
          A take profit counts at exactly the target. A stop counts at the minute close where it was crossed, which can be worse
          than the stop, as a real exit can be. We check trades at minute closes, while the bot watches every trade, so its fills
          can differ in both directions.
        </p>
      </Section>

      <Section id="slow-bad-news" title="How slow bad news is tested">
        <p>
          The idea: people don&apos;t like to believe bad news, so they underreact when it arrives a little at a time. A stock
          that falls on many small down days may keep falling behind, while one that drops on a few big days gets noticed and
          priced faster. This follows a published finding called &ldquo;frog in the pan&rdquo; (Da, Gurun, and Warachka, 2014).
        </p>
        <p>
          We test it on 10 years of free daily closes from Yahoo for every stock listed on NASDAQ today, against SPY. The rules
          were set before we looked at the data, and the main test is the 3-month slow slide. The run repeats once a week after
          the close.
        </p>
        <dl className="flex flex-col gap-xs">
          <Term name="Losers and screens">
            On each formation day, we take stocks that cost at least $3, trade a median of at least $15M a day over 20 sessions,
            and have no gaps in the window. The losers are the bottom 20% by return over the lookback (3 or 6 months), and only
            those that actually fell.
          </Term>
          <Term name="Slide score">
            For a falling stock, the share of up days minus the share of down days over the lookback. A stock that fell on many
            small down days scores low. The half of the losers with the lowest score is the <strong>slow slide</strong> group.
            The other half is the <strong>sudden drop</strong> group.
          </Term>
          <Term name="Timing">
            Each group is entered at the close one trading day after the formation day, so nothing uses a price you couldn&apos;t
            have seen. It&apos;s held 21 trading days, about one month. Months never overlap, so each one is an independent test.
            A stock with missing prices keeps its last close.
          </Term>
          <Term name="Hedged paper-short and costs">
            The test shorts the group in equal dollars and buys SPY for the same total, so a market move mostly cancels out. Each
            month pays 0.10% for the stock&apos;s round trip, 0.02% for SPY&apos;s, and borrow at 0.5% a year, about 0.16% in
            all. The avoid-list result is the same gap before any cost: what skipping the group would have saved.
          </Term>
          <Term name="Older and newest months">
            The oldest 70% of the months are a first look. The newest 30% judge. We need at least 20 newest months before we
            judge at all.
          </Term>
          <Term name="Honesty checks">
            On the newest months, the average after costs must be above zero, and its 95% interval must not include zero. The
            older months must not have lost money, so the result is steady. The group must do worse than at least 95% of 1,000
            random groups of the same size drawn from the same stocks. Last, it must pass after we correct for the 6 versions we
            tested (2 lookbacks times 3 groups) with the Benjamini-Hochberg method at q = 0.10.
          </Term>
          <Term name="Verdict">
            <strong>Too early to tell</strong> means fewer than 20 newest months. <strong>Not significant after costs</strong>{' '}
            means at least one check failed, and the page lists which. <strong>Paper test only</strong> means every check
            passed. The page leads with the main test, not with whichever version looks best.
          </Term>
        </dl>
        <p>
          The page offers the list two ways. The default is an avoid list: stocks to skip before you paper-buy. The hedged
          paper-short is opt-in. Neither links to the Bot page. You place any paper order yourself, and nothing here places a
          real one.
        </p>
      </Section>

      <Section id="limits" title="Limits of the data">
        <ul className="flex list-disc flex-col gap-xxs pl-sm">
          <li>
            Prices come from Yahoo Finance through an unofficial library. They can be delayed, missing or wrong, and there is
            no service guarantee.
          </li>
          <li>
            Order book data is top of book only: the best bid and ask, from Alpaca&apos;s free IEX feed when API keys are set.
            IEX is one exchange, so its spread is usually wider than the whole market&apos;s. Mid-price, spread and imbalance
            use those best prices only; deeper levels are not shown. Without keys these measures are shown as unavailable
            rather than estimated.
          </li>
          <li>
            The analysis page uses daily bars, so its forecast horizon is one trading day. The Quant page also uses Yahoo&apos;s
            1-minute bars (last 7 sessions, up to a minute late) and hourly bars (last 2 years).
          </li>
          <li>
            Z-scores use the plain mean and standard deviation. A few very large moves widen the spread, which makes
            smaller moves look less unusual.
          </li>
          <li>
            About 125 test days is a small sample. A good-looking result can still be luck. The page warns you when the sample
            is small or the model doesn&apos;t beat random.
          </li>
          <li>
            The outlier table is replaced on every scan, so we keep no history of past outliers to test against. The universe is
            today&apos;s NASDAQ listings, so stocks that were delisted are missing (survivorship). For both reasons, we
            haven&apos;t measured whether following or fading an outlier makes money.
          </li>
          <li>
            Slow bad news uses today&apos;s NASDAQ list for all 10 years, so stocks delisted since then are missing. Some fell
            further before they left, and some were bought out at a premium, so the bias can go either way. Borrow fees for
            hard-to-borrow stocks can be far above the 0.5% a year we assume.
          </li>
          <li>
            Lead-lag uses minute bars. The free Alpaca feed shows IEX trades only, a small share of all volume, so a price can
            trail the whole market by a bar or more.
          </li>
          <li>Past returns don&apos;t predict future returns reliably. Nothing here is a recommendation.</li>
        </ul>
      </Section>
    </article>
  );
}
