/**
 * Plain-language meaning for every signal on the site, kept in one place so the wording stays
 * consistent and testable. `means`: what the number says, in ordinary words. `notMeans`: what it
 * doesn't say, where that matters. `anchor`: the /methodology section that explains it in full.
 */

export type MethodologyAnchor = 'outliers' | 'analysis' | 'validation' | 'quant' | 'lead-lag' | 'slow-bad-news' | 'limits';

export interface Definition {
  term: string;
  means: string;
  notMeans?: string;
  anchor: MethodologyAnchor;
}

export const DEFINITIONS = {
  // ---------------------------------------------------------------- outliers
  'outlier.zscore': {
    term: 'Z-score',
    means: "How far this stock's return sits from the average stock, counted in standard deviations.",
    notMeans: "A big z-score says the move is unusual. It doesn't say whether the move will continue or reverse.",
    anchor: 'outliers',
  },
  'outlier.score': {
    term: 'Score',
    means: 'How unusual the move is on both windows together. Higher is more unusual.',
    notMeans: "It isn't a forecast or a buy signal. We haven't measured what these stocks do next.",
    anchor: 'outliers',
  },
  'outlier.direction': {
    term: 'Direction',
    means: 'Up or down on the window that crossed the ±2 line. Mixed means the two windows disagree.',
    notMeans: 'It describes the past move, not where the price goes next.',
    anchor: 'outliers',
  },

  // ---------------------------------------------------------------- lead-lag
  'leadlag.pair': {
    term: 'Leader → follower',
    means: 'The leader tended to move first, and the follower moved after it. A guide trades the follower only.',
    notMeans: 'Which one leads was picked on the older days, and it can flip on new data.',
    anchor: 'lead-lag',
  },
  'leadlag.lag': {
    term: 'Lag',
    means: "How long after the leader's moves the follower's moves lined up best.",
    notMeans: "A lag of one bar (1 min on minute bars) can also come from stale prices, so it isn't proof you can trade it.",
    anchor: 'lead-lag',
  },
  'leadlag.strength': {
    term: 'Lead strength',
    means: "How much better the leader's moves line up with the follower's later moves than the other way round.",
    notMeans: "It's a gap between two correlations, not a profit.",
    anchor: 'lead-lag',
  },
  'leadlag.hitRate': {
    term: 'Direction hit rate',
    means: 'How often the follower moved the same way as the leader within the max wait. A coin flip scores about 50%.',
    notMeans: "It counts direction only, from the bar the leader moved, with no cost. A hit rate isn't profit after costs.",
    anchor: 'lead-lag',
  },
  'leadlag.inSample': {
    term: 'In sample',
    means: 'The older days, used to pick which ticker leads.',
    notMeans: 'A number measured on the same days used to pick the leader tends to look better than it is.',
    anchor: 'lead-lag',
  },
  'leadlag.outOfSample': {
    term: 'Out of sample',
    means: 'The newest days, tested after the leader was picked on the older days.',
    notMeans: 'There are fewer events here, so luck moves this number more.',
    anchor: 'lead-lag',
  },
  'leadlag.avgMove': {
    term: 'Avg follower move',
    means: "The follower's average move in the leader's direction by the end of the max wait.",
    notMeans: "It's before costs and assumes you got in on the bar the leader moved, which you can't.",
    anchor: 'lead-lag',
  },
  'leadlag.pValue': {
    term: 'Out-of-sample p-value',
    means: 'The chance that coin flips would match at least this many directions on the newest days.',
    notMeans: 'A scan tests about 45 pairs, so a few look significant by luck. Check the corrected result.',
    anchor: 'lead-lag',
  },
  'leadlag.fdr': {
    term: 'After correction',
    means: 'Whether the pair still passes after we correct for every pair tested in the same run (Benjamini-Hochberg, q = 0.10).',
    notMeans: 'Passing means about 1 in 10 passing pairs or fewer is expected to be luck. It says nothing about costs.',
    anchor: 'lead-lag',
  },
  'leadlag.net': {
    term: 'Net per trade, one bar late',
    means: "The average result of the guide's paper trades on the newest days, entering one bar after the signal and paying the round-trip cost.",
    notMeans: "It's measured on minute closes. Fills on the bot can be worse.",
    anchor: 'lead-lag',
  },
  'leadlag.interval': {
    term: '95% interval',
    means: 'The range the true average per trade most likely sits in.',
    notMeans: "If the range includes zero, there's no proven edge.",
    anchor: 'lead-lag',
  },
  'leadlag.cost': {
    term: 'Round-trip cost',
    means: 'The assumed cost of one buy and one sell: the live IEX spread when we have quotes, else 0.10%.',
    notMeans: "IEX is one exchange, so its spread is often wider than the whole market's. Fees and slippage can add more.",
    anchor: 'lead-lag',
  },
  'leadlag.verdict': {
    term: 'Verdict',
    means: 'Too early to tell, Not significant after costs, or Paper test only. Only a pair that passes every check gets Paper test only.',
    notMeans: "Paper test only isn't proof the pair makes money. It means a paper test is worth running.",
    anchor: 'lead-lag',
  },

  // ---------------------------------------------------------------- slow bad news
  'sbn.pastReturn': {
    term: 'Past return',
    means: "The stock's return over the lookback, ending at the last close.",
    notMeans: 'A big fall on its own is not the signal. How the fall happened is.',
    anchor: 'slow-bad-news',
  },
  'sbn.slideScore': {
    term: 'Slide score',
    means: 'For a falling stock, the share of up days minus the share of down days. The lower it is, the more the fall came in many small steps.',
    notMeans: "It doesn't say how far the stock fell. A stock can fall a lot on a few days and still score near zero.",
    anchor: 'slow-bad-news',
  },
  'sbn.group': {
    term: 'Group',
    means: 'Slow slide is the half of the biggest losers with the lowest slide score. Sudden drop is the other half.',
    notMeans: 'Being on the slow-slide list is a flag to look closer, not a forecast for one stock.',
    anchor: 'slow-bad-news',
  },
  'sbn.net': {
    term: 'Net a month',
    means: 'The average result of a hedged paper-short held one month: short the group in equal dollars, buy SPY for the same total, and pay the costs.',
    notMeans: 'Months swing widely, so an average over a few dozen months can still be luck.',
    anchor: 'slow-bad-news',
  },
  'sbn.avoided': {
    term: 'Avoid-list result',
    means: 'How far the group fell behind SPY on average each month. That is what skipping these stocks would have saved you.',
    notMeans: "It's before any cost, and it only helps if you would have bought these stocks.",
    anchor: 'slow-bad-news',
  },
  'sbn.inSample': {
    term: 'Older months',
    means: 'The oldest 70% of the months in the history. We set the rules before we looked, so these are a second test, not a fit.',
    anchor: 'slow-bad-news',
  },
  'sbn.outOfSample': {
    term: 'Newest months',
    means: 'The newest 30% of the months. The verdict is judged on these.',
    notMeans: 'There are only a few dozen, so luck moves this number a lot.',
    anchor: 'slow-bad-news',
  },
  'sbn.interval': {
    term: '95% interval',
    means: 'The range the true average month most likely sits in.',
    notMeans: "If the range includes zero, there's no proven edge.",
    anchor: 'slow-bad-news',
  },
  'sbn.pValue': {
    term: 'Chance it is luck',
    means: 'The chance of an average this good on the newest months if the true average were zero.',
    notMeans: 'We tested 6 versions, so one of them can look good by luck. Check the corrected result.',
    anchor: 'slow-bad-news',
  },
  'sbn.beatsRandom': {
    term: 'Beats random',
    means: 'The share of 1,000 random groups of the same size, drawn from the same stocks, that the group did worse than. We need 95%.',
    notMeans: 'Random groups share the same months, so this check is easier to pass than the chance it is luck.',
    anchor: 'slow-bad-news',
  },
  'sbn.fdr': {
    term: 'After correction',
    means: 'Whether the version still passes after we correct for all 6 versions we tested (Benjamini-Hochberg, q = 0.10).',
    notMeans: 'It says nothing about costs or how steady the result is.',
    anchor: 'slow-bad-news',
  },
  'sbn.verdict': {
    term: 'Verdict',
    means: 'Too early to tell, Not significant after costs, or Paper test only. Only a version that passes every check gets Paper test only.',
    notMeans: "Paper test only isn't proof the strategy makes money. It means a paper test is worth running.",
    anchor: 'slow-bad-news',
  },

  // ---------------------------------------------------------------- quant and analysis
  'quant.forecast': {
    term: 'Forecast',
    means: "The model's expected return for the next bar, in basis points (100 bps = 1%).",
    notMeans: 'A forecast can be real and still smaller than your trading cost.',
    anchor: 'analysis',
  },
  'quant.strength': {
    term: 'Strength',
    means: 'The forecast compared with a typical move, from −1 to +1. Between −0.15 and +0.15 counts as no lean.',
    notMeans: "Strong doesn't mean likely. It means big compared with the usual move.",
    anchor: 'analysis',
  },
  'quant.hitRate': {
    term: 'Hit rate',
    means: "How often the forecast's direction matched what happened, on test data the models never saw.",
    notMeans: "It counts direction only. A 55% hit rate can still lose money after costs.",
    anchor: 'analysis',
  },
  'quant.ev': {
    term: 'Expected value',
    means: 'The average result per bar of following the forecast.',
    notMeans: "Each panel says whether it's before or after costs. Before costs, it isn't money you keep.",
    anchor: 'analysis',
  },
  'quant.sharpe': {
    term: 'Sharpe',
    means: 'Average return divided by how much it swings, scaled to a year. Higher means steadier.',
    notMeans: 'On a short test, one lucky run can make it look much better.',
    anchor: 'analysis',
  },
  'quant.walkForward': {
    term: 'Walk-forward',
    means: 'The models are re-fit many times, and each fit is tested only on the data that comes after it.',
    notMeans: "Passing means the edge didn't depend on one lucky split. It doesn't prove the edge will last.",
    anchor: 'validation',
  },
  'quant.randomBaseline': {
    term: 'Beats random',
    means: 'The share of 1,000 random up or down strategies the model beat on test data. We need 95%.',
    notMeans: 'Below 95%, the result looks like luck.',
    anchor: 'validation',
  },
  'quant.costCheck': {
    term: 'Cost check',
    means: 'Compares the size of the forecast move with the cost of one buy and one sell.',
    notMeans: 'If the forecast is smaller than the cost, trading costs take any edge.',
    anchor: 'analysis',
  },
  'quant.liveVerdict': {
    term: 'Is it working?',
    means: 'Compares the live hit rate with the range the backtest predicts for that many signals.',
    notMeans: "With few scored signals, luck decides the result, so the page says it's too early to tell.",
    anchor: 'quant',
  },
} as const satisfies Record<string, Definition>;

export type DefinitionId = keyof typeof DEFINITIONS;

export function definition(id: DefinitionId): Definition {
  return DEFINITIONS[id];
}

export function methodologyHref(id: DefinitionId): string {
  return `/methodology#${DEFINITIONS[id].anchor}`;
}
