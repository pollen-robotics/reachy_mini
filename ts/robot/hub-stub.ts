// Stands in for `@huggingface/hub` in the robot runtime bundle: robot code
// never signs in (the daemon's app link needs no OAuth), and the real package
// pulls Node built-ins a Deno sandbox doesn't grant.
function unavailable(): never {
    throw new Error('Hugging Face sign-in is not available on the robot');
}
export const oauthHandleRedirectIfPresent = async (): Promise<false> => false;
export const oauthLoginUrl = async (): Promise<string> => unavailable();
