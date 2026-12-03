'use client';

import { useId } from 'react';
import { money } from '@/lib/format';
import { lossPerTrade, sizeOrder } from '@/lib/paper';

/**
 * Type a max position and see whole shares and dollars, sized the way the bot's risk check sizes an entry.
 * With a stop, it also shows the loss on one trade that hits the stop, including the round-trip cost.
 */
export function PositionCalculator({
  max,
  onMaxChange,
  price,
  fraction = 1,
  stopPct,
  costPct = 0,
  priceNote,
}: {
  max: string;
  onMaxChange: (value: string) => void;
  price: number | null;
  /** Share of the max to hold, −1 to +1. The sign picks long or short. */
  fraction?: number;
  stopPct?: number;
  costPct?: number;
  priceNote?: string;
}) {
  const id = useId();
  const value = Number(max);
  const valid = max.trim() !== '' && Number.isFinite(value) && value > 0;
  const side = fraction < 0 ? 'Short' : 'Long';
  const room = valid ? value * Math.abs(fraction) : 0;
  const order = valid && price ? sizeOrder(value, price, fraction) : null;

  let size: string;
  if (!valid) size = 'Enter an amount to see the size in dollars and shares.';
  else if (fraction === 0) size = 'Size: $0. Stay flat.';
  else if (!price) size = `${side} up to ${money(room)}. We don't have a price to count shares.`;
  else if (order!.shares === 0) size = `One share costs ${money(price)}, more than your ${money(room)}. Raise the max or skip the trade.`;
  else size = `${side} ${order!.shares.toLocaleString('en-US')} ${order!.shares === 1 ? 'share' : 'shares'}, about ${money(order!.dollars)}.`;

  const position = order ? order.dollars : room;
  const loss = valid && stopPct !== undefined && position > 0 ? lossPerTrade(position, stopPct, costPct) : null;

  return (
    <div className="flex flex-wrap items-end gap-xs">
      <div className="flex flex-col gap-xxxs">
        <label htmlFor={id} className="text-caption-upper uppercase text-body">
          Your max position ($)
        </label>
        <input
          id={id}
          type="number"
          inputMode="decimal"
          min={0}
          step={100}
          placeholder="Amount"
          value={max}
          onChange={(e) => onMaxChange(e.target.value)}
          className="h-lg w-xxl rounded-sm border border-hairline bg-canvas px-xs text-body-md text-ink tabular"
        />
      </div>
      <div className="flex flex-col gap-xxxs pb-xxs" role="status">
        <p className="text-body-md text-ink">{size}</p>
        {loss !== null && (
          <p className="text-body-sm">
            Loss on one trade that hits the stop: about {money(loss)} ({stopPct}% stop plus {costPct.toFixed(2)}% cost). A stop
            fills at the market after the price crosses it, so it can lose more.
          </p>
        )}
        {priceNote && price ? <p className="text-caption text-body">{priceNote}</p> : null}
      </div>
    </div>
  );
}
