import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DEFINITIONS, methodologyHref, type DefinitionId } from '@/lib/definitions';
import { Meaning } from '@/components/ui/definition';

const BANNED = /\b(simply|just|easy|easily|seamless(ly)?|delve|please|leverage|unlock|robust|empower|harness|game-changer|cutting-edge)\b/i;
const ids = Object.keys(DEFINITIONS) as DefinitionId[];
const methodology = readFileSync(path.resolve(__dirname, '../app/methodology/page.tsx'), 'utf8');

describe('definitions copy', () => {
  it.each(ids)('%s follows the house style', (id) => {
    const d = DEFINITIONS[id];
    for (const text of [d.term, d.means, 'notMeans' in d ? d.notMeans : '']) {
      expect(text).not.toMatch(BANNED);
      expect(text).not.toMatch(/[—–]|\.\.\.|…/); // no dashes or ellipses for effect
      expect(text).not.toMatch(/accuracy/i); // the visible name is "direction hit rate"
    }
    expect(d.means.trim().endsWith('.')).toBe(true);
  });

  it('points every definition at a section that exists and is in the on-page nav', () => {
    for (const id of ids) {
      const anchor = DEFINITIONS[id].anchor;
      expect(methodology).toContain(`{ id: '${anchor}',`);
      expect(methodology).toContain(`<Section id="${anchor}"`);
    }
    expect(methodologyHref('leadlag.hitRate')).toBe('/methodology#lead-lag');
  });

  it('says what a hit rate does not mean', () => {
    expect(DEFINITIONS['leadlag.hitRate'].notMeans).toContain("isn't profit after costs");
    expect(DEFINITIONS['quant.hitRate'].notMeans).toContain('lose money after costs');
  });
});

describe('Meaning', () => {
  it('shows the meaning and opens the rest in place', async () => {
    render(<Meaning id="leadlag.lag" />);
    expect(screen.getByText(DEFINITIONS['leadlag.lag'].means)).toBeInTheDocument();
    const more = screen.getByText('More');
    await userEvent.click(more);
    expect(screen.getByText(DEFINITIONS['leadlag.lag'].notMeans)).toBeVisible();
    expect(screen.getByRole('link', { name: 'How we measure this' })).toHaveAttribute('href', '/methodology#lead-lag');
  });
});
