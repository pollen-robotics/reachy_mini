/** The app's own page, keeping this URL's parameters (`?config=`...). */
export function lanAppUrl(embedPath: string, here: string = window.location.href): string {
  const url = new URL(embedPath, here);
  new URL(here).searchParams.forEach((value, key) => {
    if (!url.searchParams.has(key)) url.searchParams.set(key, value);
  });
  return url.toString();
}
