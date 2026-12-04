import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { detectPlatform, DISMISS_KEY, INSTALL_NOTE, INSTALL_STEPS, isStandalone, shouldOfferInstall } from '@/lib/install';

let pathname = '/';
vi.mock('next/navigation', () => ({ usePathname: () => pathname }));

const IPHONE = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Version/18.0 Mobile/15E148 Safari/604.1';
const IPAD_DESKTOP = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/18.0 Safari/605.1.15';
const ANDROID = 'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 Chrome/131.0 Mobile Safari/537.36';
const WINDOWS = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36';

const BANNED = /\b(simply|just|easy|easily|seamless(ly)?|delve|please|leverage|unlock|robust|empower|harness)\b/i;

function setUserAgent(ua: string, touch = 0) {
  Object.defineProperty(navigator, 'userAgent', { value: ua, configurable: true });
  Object.defineProperty(navigator, 'maxTouchPoints', { value: touch, configurable: true });
}

function setStandalone(on: boolean) {
  window.matchMedia = vi.fn().mockReturnValue({ matches: on, addEventListener: vi.fn(), removeEventListener: vi.fn() });
}

describe('detectPlatform', () => {
  it('finds iPhone, Android, and desktop', () => {
    expect(detectPlatform(IPHONE)).toBe('ios');
    expect(detectPlatform(ANDROID)).toBe('android');
    expect(detectPlatform(WINDOWS)).toBe('other');
  });

  it('treats an iPad that reports a Mac user agent as iOS, but not a real Mac', () => {
    expect(detectPlatform(IPAD_DESKTOP, 5)).toBe('ios');
    expect(detectPlatform(IPAD_DESKTOP, 0)).toBe('other');
  });
});

describe('isStandalone and shouldOfferInstall', () => {
  it('counts either signal as installed', () => {
    expect(isStandalone(true)).toBe(true);
    expect(isStandalone(false, true)).toBe(true);
    expect(isStandalone(false, undefined)).toBe(false);
  });

  it('offers install on phones only until installed or closed', () => {
    const base = { standalone: false, dismissed: false, canPrompt: false };
    expect(shouldOfferInstall({ ...base, platform: 'ios' })).toBe(true);
    expect(shouldOfferInstall({ ...base, platform: 'android' })).toBe(true);
    expect(shouldOfferInstall({ ...base, platform: 'other' })).toBe(false);
    expect(shouldOfferInstall({ ...base, platform: 'other', canPrompt: true })).toBe(true);
    expect(shouldOfferInstall({ ...base, platform: 'ios', standalone: true })).toBe(false);
    expect(shouldOfferInstall({ ...base, platform: 'android', dismissed: true })).toBe(false);
  });
});

describe('install copy', () => {
  it('follows house style', () => {
    const text = [INSTALL_NOTE, ...Object.values(INSTALL_STEPS).flatMap((g) => [g.title, g.browser, ...g.steps])].join(' ');
    expect(text).not.toMatch(BANNED);
    expect(text).not.toMatch(/ [–—-] |\.\.\.|…/);
    expect(text).toContain('BILLIONS');
  });

  it('names the real controls on each phone', () => {
    expect(INSTALL_STEPS.ios.steps.join(' ')).toMatch(/Add to Home Screen/);
    expect(INSTALL_STEPS.android.steps.join(' ')).toMatch(/Install app/);
  });
});

describe('InstallBar', () => {
  beforeEach(() => {
    localStorage.clear();
    pathname = '/';
    setStandalone(false);
  });

  it('shows the how-to link on an iPhone and hides after you close it', async () => {
    setUserAgent(IPHONE);
    const { InstallBar } = await import('@/components/install-bar');
    const { unmount } = render(<InstallBar />);
    const link = await screen.findByRole('link', { name: 'Install' });
    expect(link).toHaveAttribute('href', '/install#iphone');

    await userEvent.setup().click(screen.getByRole('button', { name: 'Close the install bar' }));
    expect(screen.queryByRole('complementary', { name: 'Install the app' })).not.toBeInTheDocument();
    expect(localStorage.getItem(DISMISS_KEY)).toBe('1');
    unmount();

    render(<InstallBar />);
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.queryByRole('link', { name: 'Install' })).not.toBeInTheDocument();
  });

  it('points Android to the Android steps', async () => {
    setUserAgent(ANDROID);
    const { InstallBar } = await import('@/components/install-bar');
    render(<InstallBar />);
    expect(await screen.findByRole('link', { name: 'Install' })).toHaveAttribute('href', '/install#android');
  });

  it('stays hidden inside the installed app and on desktop', async () => {
    const { InstallBar } = await import('@/components/install-bar');
    setUserAgent(IPHONE);
    setStandalone(true);
    const { unmount } = render(<InstallBar />);
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.queryByRole('link', { name: 'Install' })).not.toBeInTheDocument();
    unmount();

    setStandalone(false);
    setUserAgent(WINDOWS);
    render(<InstallBar />);
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.queryByRole('link', { name: 'Install' })).not.toBeInTheDocument();
  });

  it('opens the browser install dialog when Chrome offers one', async () => {
    setUserAgent(ANDROID);
    const { InstallBar } = await import('@/components/install-bar');
    render(<InstallBar />);
    const prompt = vi.fn().mockResolvedValue(undefined);
    const event = Object.assign(new Event('beforeinstallprompt'), {
      prompt,
      userChoice: Promise.resolve({ outcome: 'accepted' }),
    });
    window.dispatchEvent(event);

    await userEvent.setup().click(await screen.findByRole('button', { name: 'Install' }));
    expect(prompt).toHaveBeenCalledOnce();
  });
});

describe('Install page', () => {
  it('lists both phones and puts yours first', async () => {
    setUserAgent(ANDROID);
    setStandalone(false);
    const { InstallView } = await import('@/app/install/install-view');
    render(<InstallView />);
    const headings = await screen.findAllByRole('heading', { level: 2 });
    await screen.findByText('Your phone');
    expect(screen.getAllByRole('heading', { level: 2 }).map((h) => h.textContent)).toEqual(['Android', 'iPhone and iPad']);
    expect(headings).toHaveLength(2);
  });
});

describe('TabBar', () => {
  it('shows all five sections and marks the current one', async () => {
    pathname = '/quant/AAPL';
    const { TabBar } = await import('@/components/tab-bar');
    render(<TabBar />);
    const nav = screen.getByRole('navigation', { name: 'Sections' });
    const links = nav.querySelectorAll('a');
    expect([...links].map((a) => a.textContent)).toEqual(['Outliers', 'Quant', 'Lead-lag', 'Bot', 'Methods']);
    expect(screen.getByRole('link', { name: 'Quant' })).toHaveAttribute('aria-current', 'page');
    expect(screen.getByRole('link', { name: 'Bot' })).not.toHaveAttribute('aria-current');
  });
});
