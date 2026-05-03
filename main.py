import os
import time
import asyncio
import base64
import httpx
from dotenv import load_dotenv
from rapidfuzz.fuzz import ratio

# Load variables from .env into the program
# Example:
# SPOTIFY_CLIENT_ID=...
# SPOTIFY_CLIENT_SECRET=...
load_dotenv()


# =========================================================
# SHARED HTTP CLIENT
# =========================================================
# Instead of creating a brand new HTTP client for every request,
# we keep one shared AsyncClient alive and reuse it.
# This usually makes async API-heavy programs faster.

_http_client = None


async def get_http_client():
    """
    Return the shared AsyncClient.
    If it doesn't exist yet, create it once.
    """
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=15.0)
    return _http_client


async def close_http_client():
    """
    Close the shared AsyncClient when the program finishes.
    This is good cleanup practice.
    """
    global _http_client
    if _http_client is not None:
        await _http_client.aclose()
        _http_client = None


# =========================================================
# QUERY BUILDERS
# =========================================================
# These helper functions build clean search strings for
# Spotify / YouTube / Audius / general search use.


def build_search_query(genres=None, song_name="", artist_name=""):
    """
    Build a plain text query by combining:
    - genres
    - artist name
    - song name

    Used mainly for YouTube / Audius style searches.
    """
    parts = []

    if genres:
        parts.extend([g.strip() for g in genres if g.strip()])

    if artist_name.strip():
        parts.append(artist_name.strip())

    if song_name.strip():
        parts.append(song_name.strip())

    return " ".join(parts).strip()


def spotify_escape(value: str) -> str:
    """
    Spotify search handles quoted multi-word fields better.
    Example:
      Fit For A King -> "Fit For A King"
      rock -> rock
    """
    value = value.strip()
    if not value:
        return ""
    return f'"{value}"' if " " in value else value


def build_spotify_exact_query(song_name="", artist_name=""):
    """
    Build an 'exact-ish' Spotify track query using Spotify field syntax.

    Example output:
      track:Oblivion artist:"Fit For A King"
    """
    parts = []

    if song_name.strip():
        parts.append(f"track:{spotify_escape(song_name)}")

    if artist_name.strip():
        parts.append(f"artist:{spotify_escape(artist_name)}")

    return " ".join(parts).strip()


def build_spotify_broad_queries(genres=None, artist_name=""):
    """
    Build broader Spotify queries for genre-based discovery.

    Example:
      genre:metalcore artist:"Fit For A King"
      genre:rock artist:"Fit For A King"

    Returns a LIST of queries so each genre can be searched separately.
    """
    queries = []
    clean_genres = [g.strip() for g in (genres or []) if g.strip()]
    artist_part = f"artist:{spotify_escape(artist_name)}" if artist_name.strip() else ""

    if clean_genres:
        for genre in clean_genres:
            genre_part = f"genre:{spotify_escape(genre)}"
            query = " ".join(part for part in [genre_part, artist_part] if part).strip()
            if query:
                queries.append(query)
    elif artist_part:
        queries.append(artist_part)

    return queries


# =========================================================
# SMART NORMALIZATION
# =========================================================
# This section tries to clean user input before searching.
#
# Goal:
# - fix weird capitalization
# - remove junk words like "official video"
# - split combined song/artist inputs
# - optionally use Google if the input looks messy


def clean_user_text(text: str) -> str:
    """
    Basic whitespace cleanup.
    Turns messy spacing into normal spacing.
    """
    text = (text or "").strip()
    return " ".join(text.split())


def title_case_loose(text: str) -> str:
    """
    Light title formatting.

    Example:
      "fit for a king" -> "Fit for a King"
      "EDM" stays "EDM"

    This is not perfect grammar title casing,
    just enough to make the printed output cleaner.
    """
    if not text:
        return text

    small_words = {"a", "an", "and", "the", "of", "in", "on", "to", "for", "by", "feat", "ft"}
    words = text.split()
    cleaned = []

    for i, word in enumerate(words):
        lower = word.lower()

        if word.isupper() and len(word) <= 4:
            cleaned.append(word)
        elif i > 0 and lower in small_words:
            cleaned.append(lower)
        else:
            cleaned.append(word[:1].upper() + word[1:].lower() if word else word)

    return " ".join(cleaned)


def strip_noise_tokens(text: str) -> str:
    """
    Remove common junk words users often paste into song titles,
    such as:
      - official video
      - lyrics
      - audio
    """
    if not text:
        return text

    noise = [
        "(official video)", "(official audio)", "(lyrics)", "(lyric video)",
        "[official video]", "[official audio]", "[lyrics]", "[lyric video]",
        "official video", "official audio", "lyric video", "lyrics video",
        "lyrics", "audio", "video"
    ]

    lowered = text.lower()

    for token in noise:
        lowered = lowered.replace(token, "")

    return " ".join(lowered.split()).strip(" -|:").strip()


def split_combined_song_artist(song_name="", artist_name=""):
    """
    If the user accidentally puts BOTH values into one field,
    try splitting them.

    Example inputs:
      "Oblivion - Fit For A King"
      "Oblivion by Fit For A King"
    """
    song_name = clean_user_text(song_name)
    artist_name = clean_user_text(artist_name)

    if song_name and artist_name:
        return song_name, artist_name

    source = song_name or artist_name
    if not source:
        return song_name, artist_name

    lower_source = source.lower()

    # Example: "Oblivion by Fit For A King"
    if " by " in lower_source:
        idx = lower_source.find(" by ")
        left = source[:idx].strip(" -|:.")
        right = source[idx + 4:].strip(" -|:.")
        return left, right

    # Example: "Oblivion - Fit For A King"
    separators = [" - ", " – ", " — "]
    for sep in separators:
        if sep in source:
            left, right = source.split(sep, 1)
            left = left.strip(" -|:.")
            right = right.strip(" -|:.")
            return left, right

    return song_name, artist_name


def looks_like_needs_google(song_name="", artist_name=""):
    """
    Decide whether the input looks messy enough to justify
    using Google Custom Search as a cleanup fallback.

    This helps avoid wasting Google API quota when input
    is already clean.
    """
    song_name = clean_user_text(song_name)
    artist_name = clean_user_text(artist_name)

    if not song_name and not artist_name:
        return False

    combined = f"{song_name} {artist_name}".strip().lower()

    # If one side is missing, Google may help
    if not song_name or not artist_name:
        return len(combined) > 3

    suspicious_tokens = [
        "official", "lyrics", "audio", "video", "feat.", "ft.", "|", "/", "\\"
    ]

    if any(token in combined for token in suspicious_tokens):
        return True

    if len(song_name) <= 2 or len(artist_name) <= 2:
        return True

    punctuation_count = sum(1 for c in combined if c in "-|:/[]()")
    if punctuation_count >= 3:
        return True

    return False


async def normalize_query_with_google(song_name="", artist_name=""):
    """
    Use Google Custom Search as a fallback input normalizer.

    This does NOT power your actual recommendation search.
    It only tries to clean the user's song/artist input first.

    If Google keys are missing or the request fails,
    it safely falls back to the original values.
    """
    song_name = clean_user_text(song_name)
    artist_name = clean_user_text(artist_name)

    google_api_key = os.getenv("GOOGLE_API_KEY")
    google_cse_id = os.getenv("GOOGLE_CSE_ID")

    if not google_api_key or not google_cse_id:
        return song_name, artist_name

    query_parts = []
    if song_name:
        query_parts.append(song_name)
    if artist_name:
        query_parts.append(artist_name)

    query = " ".join(query_parts) + " official song artist"

    try:
        client = await get_http_client()
        response = await client.get(
            "https://www.googleapis.com/customsearch/v1",
            params={
                "key": google_api_key,
                "cx": google_cse_id,
                "q": query,
                "num": 3,
            },
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()

        items = data.get("items", [])
        if not items:
            return song_name, artist_name

        # Try to infer song/artist from result title/snippet text
        for item in items:
            title = clean_user_text(item.get("title", ""))
            snippet = clean_user_text(item.get("snippet", ""))
            combined = f"{title} | {snippet}"
            lower_combined = combined.lower()

            if " by " in lower_combined:
                idx = lower_combined.find(" by ")
                left = combined[:idx].strip(" -|:.")
                right = combined[idx + 4:].split("|")[0].strip(" -|:.")

                possible_song = song_name or left
                possible_artist = artist_name or right

                return title_case_loose(possible_song), title_case_loose(possible_artist)

            if " - " in combined:
                left, right = combined.split(" - ", 1)
                left = left.strip(" |:.")
                right = right.split("|")[0].strip(" |:.")

                if not artist_name and not song_name:
                    return title_case_loose(right), title_case_loose(left)
                if not artist_name:
                    return title_case_loose(song_name), title_case_loose(left)
                if not song_name:
                    return title_case_loose(right), title_case_loose(artist_name)

        return title_case_loose(song_name), title_case_loose(artist_name)

    except Exception as e:
        print(f"Google normalization failed: {e}")
        return title_case_loose(song_name), title_case_loose(artist_name)


async def smart_normalize_query(song_name="", artist_name=""):
    """
    Main input-cleaning pipeline:
    1. clean whitespace
    2. strip junk words
    3. split combined input if needed
    4. apply light title casing
    5. call Google only if the input looks messy
    """
    song_name = clean_user_text(song_name)
    artist_name = clean_user_text(artist_name)

    song_name = strip_noise_tokens(song_name)
    artist_name = strip_noise_tokens(artist_name)

    song_name, artist_name = split_combined_song_artist(song_name, artist_name)

    song_name = title_case_loose(song_name)
    artist_name = title_case_loose(artist_name)

    if looks_like_needs_google(song_name, artist_name):
        return await normalize_query_with_google(song_name, artist_name)

    return song_name, artist_name


# =========================================================
# SPOTIFY
# =========================================================
# This section handles:
# - Spotify token login
# - Spotify search
# - Artist genre lookups
# - caching token + artist genres
#
# The artist genre lookup is important because it makes your
# "Genre Match" score use real Spotify genre metadata instead
# of guessing from title text.

_spotify_token_cache = {
    "token": None,
    "expires_at": 0.0,
}

# Cache artist_id -> genre list
_artist_genre_cache = {}

SPOTIFY_SEARCH_MIN_LIMIT = 1
SPOTIFY_SEARCH_MAX_LIMIT = 10
SPOTIFY_SEARCH_DEFAULT_LIMIT = 10


def clamp_spotify_limit(limit: int) -> int:
    """
    Spotify search has a limit cap.
    This function prevents invalid limit values.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return SPOTIFY_SEARCH_DEFAULT_LIMIT

    if limit < SPOTIFY_SEARCH_MIN_LIMIT:
        return SPOTIFY_SEARCH_MIN_LIMIT
    if limit > SPOTIFY_SEARCH_MAX_LIMIT:
        return SPOTIFY_SEARCH_MAX_LIMIT
    return limit


async def get_spotify_token():
    """
    Get a Spotify access token using client credentials.

    Uses caching so we don't request a new token on every call.
    """
    now = time.time()
    cached_token = _spotify_token_cache["token"]

    if cached_token and now < _spotify_token_cache["expires_at"]:
        return cached_token

    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise RuntimeError("Missing SPOTIFY_CLIENT_ID or SPOTIFY_CLIENT_SECRET")

    basic = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("utf-8")
    client = await get_http_client()

    response = await client.post(
        "https://accounts.spotify.com/api/token",
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={"grant_type": "client_credentials"},
    )

    if response.status_code >= 400:
        raise RuntimeError(f"Spotify token request failed ({response.status_code}): {response.text}")

    data = response.json()
    token = data["access_token"]
    expires_in = int(data.get("expires_in", 3600))

    # Save token in cache and refresh slightly early
    _spotify_token_cache["token"] = token
    _spotify_token_cache["expires_at"] = now + max(expires_in - 60, 0)

    return token


async def spotify_get_json(url, params=None, retries=1):
    """
    Generic Spotify GET helper.

    Handles:
    - Authorization header
    - rate limit retries (429)
    - normal JSON return
    """
    token = await get_spotify_token()
    client = await get_http_client()

    for attempt in range(retries + 1):
        response = await client.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            params=params or {},
        )

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After", "1")
            try:
                wait_seconds = max(1, int(retry_after))
            except ValueError:
                wait_seconds = 1

            if attempt < retries:
                print(f"Spotify rate limited. Retrying in {wait_seconds}s...")
                await asyncio.sleep(wait_seconds)
                continue

            raise RuntimeError(f"Spotify rate limited (429). Retry after {wait_seconds}s.")

        if response.status_code >= 400:
            raise RuntimeError(f"Spotify request failed ({response.status_code}): {response.text}")

        return response.json()

    return {}


async def spotify_search_request(query, limit=SPOTIFY_SEARCH_DEFAULT_LIMIT, retries=1):
    """
    Perform a Spotify track search request.
    """
    safe_limit = clamp_spotify_limit(limit)

    return await spotify_get_json(
        "https://api.spotify.com/v1/search",
        params={
            "q": query,
            "type": "track",
            "limit": safe_limit,
            "market": "US",
        },
        retries=retries,
    )


async def get_spotify_artist_genres(artist_id: str):
    """
    Fetch genre metadata for a Spotify artist.
    Uses caching so repeated artist lookups are fast.
    """
    if not artist_id:
        return []

    if artist_id in _artist_genre_cache:
        return _artist_genre_cache[artist_id]

    try:
        data = await spotify_get_json(
            f"https://api.spotify.com/v1/artists/{artist_id}",
            retries=1,
        )
        genres = [g.lower().strip() for g in data.get("genres", []) if g.strip()]
        _artist_genre_cache[artist_id] = genres
        return genres
    except Exception as e:
        print(f"Spotify artist genre lookup skipped for {artist_id}: {e}")
        _artist_genre_cache[artist_id] = []
        return []


async def attach_spotify_artist_genres(songs):
    """
    For Spotify songs, attach real artist genres.

    Important optimization:
    If multiple songs share the same artist ID, only request
    that artist's genres ONCE.
    """
    artist_id_to_songs = {}

    for song in songs:
        if song.get("platform") == "Spotify" and song.get("spotify_artist_id"):
            artist_id = song["spotify_artist_id"]
            artist_id_to_songs.setdefault(artist_id, []).append(song)

    if not artist_id_to_songs:
        return songs

    artist_ids = list(artist_id_to_songs.keys())
    genre_lists = await asyncio.gather(*(get_spotify_artist_genres(artist_id) for artist_id in artist_ids))

    for artist_id, genres in zip(artist_ids, genre_lists):
        for song in artist_id_to_songs[artist_id]:
            song["artist_genres"] = genres

    return songs


def parse_spotify_tracks(data):
    """
    Convert Spotify API search results into our internal song format.
    """
    songs = []

    for item in data.get("tracks", {}).get("items", []):
        artists = item.get("artists", [])
        primary_artist_id = artists[0]["id"] if artists and artists[0].get("id") else None

        songs.append({
            "platform": "Spotify",
            "title": item["name"],
            "artist": ", ".join(a["name"] for a in artists),
            "url": item["external_urls"]["spotify"],
            "popularity": item.get("popularity", 0),
            "spotify_artist_id": primary_artist_id,
            "artist_genres": [],
            "score": 0,
        })

    return songs


async def search_spotify_exact(song_name="", artist_name=""):
    """
    Exact-ish Spotify search using track + artist fields.
    """
    query = build_spotify_exact_query(song_name, artist_name)

    if not query:
        return []

    data = await spotify_search_request(query, limit=10, retries=1)
    songs = parse_spotify_tracks(data)
    await attach_spotify_artist_genres(songs)
    return songs


async def search_spotify_broad(genres=None, artist_name=""):
    """
    Broader Spotify genre discovery search.
    """
    queries = build_spotify_broad_queries(genres, artist_name)

    if not queries:
        return []

    all_songs = []
    for query in queries:
        data = await spotify_search_request(query, limit=10, retries=1)
        all_songs.extend(parse_spotify_tracks(data))

    all_songs = dedupe_songs(all_songs)
    await attach_spotify_artist_genres(all_songs)
    return all_songs


async def safe_search_spotify_exact(song_name="", artist_name=""):
    """
    Safe wrapper: never crash the whole program if Spotify fails.
    """
    try:
        return await search_spotify_exact(song_name, artist_name)
    except Exception as e:
        print(f"Spotify exact search skipped: {e}")
        return []


async def safe_search_spotify_broad(genres=None, artist_name=""):
    """
    Safe wrapper: never crash the whole program if Spotify fails.
    """
    try:
        return await search_spotify_broad(genres, artist_name)
    except Exception as e:
        print(f"Spotify broad search skipped: {e}")
        return []


# =========================================================
# YOUTUBE
# =========================================================
# This section searches YouTube for likely music results.


def looks_like_music_result(title, artist):
    """
    Filter out non-music junk like:
    - reactions
    - reviews
    - slowed/reverb edits
    - shorts
    - playlists
    """
    bad_words = [
        "reaction", "review", "tutorial", "karaoke",
        "cover", "podcast", "interview", "slowed",
        "reverb", "nightcore", "sped up", "speed up",
        "8d", "bass boosted", "live", "instrumental",
        "remix", "fan made", "edit", "lyric", "lyrics",
        "deep voice", "shorts", "#shorts", "meme",
        "playlist", "commercial", "drum chart"
    ]

    combined = f"{title} {artist}".lower()
    return not any(word in combined for word in bad_words)


def youtube_result_relevant(title, artist, song_name="", artist_name=""):
    """
    Check whether a YouTube result looks relevant enough
    to the requested song/artist.
    """
    text = f"{title} {artist}".lower()

    song_ok = True
    artist_ok = True

    if song_name.strip():
        song_ok = ratio(song_name.lower(), title.lower()) >= 45 or song_name.lower() in text

    if artist_name.strip():
        artist_ok = artist_name.lower() in text or ratio(artist_name.lower(), artist.lower()) >= 50

    return song_ok and artist_ok


async def search_youtube(genres=None, song_name="", artist_name="", broad=False):
    """
    Search YouTube.
    - broad=False = more exact song/artist search
    - broad=True = genre + artist discovery style search
    """
    api_key = os.getenv("YOUTUBE_API_KEY")

    if not api_key:
        raise RuntimeError("Missing YOUTUBE_API_KEY")

    if broad:
        query = build_search_query(genres, "", artist_name) + " official music"
    else:
        query = build_search_query([], song_name, artist_name) + " official audio music"

    query = query.strip()
    if not query:
        return []

    client = await get_http_client()
    response = await client.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": 25,
            "key": api_key,
        },
    )
    response.raise_for_status()
    data = response.json()

    songs = []
    for item in data.get("items", []):
        title = item["snippet"]["title"]
        artist = item["snippet"]["channelTitle"]

        if not looks_like_music_result(title, artist):
            continue

        if not broad and not youtube_result_relevant(title, artist, song_name, artist_name):
            continue

        songs.append({
            "platform": "YouTube",
            "title": title,
            "artist": artist,
            "url": f"https://youtube.com/watch?v={item['id']['videoId']}",
            "popularity": 0,
            "spotify_artist_id": None,
            "artist_genres": [],
            "score": 0,
        })

    return songs


async def safe_search_youtube(genres=None, song_name="", artist_name="", broad=False):
    """
    Safe YouTube wrapper.
    """
    try:
        return await search_youtube(genres, song_name, artist_name, broad=broad)
    except httpx.HTTPStatusError as e:
        print(f"YouTube search failed: {e}")
        return []
    except Exception as e:
        print(f"YouTube error: {e}")
        return []


# =========================================================
# AUDIUS
# =========================================================
# Another music source for recommendations.


async def search_audius(genres=None, song_name="", artist_name="", broad=False):
    """
    Search Audius for tracks.
    """
    api_key = os.getenv("AUDIUS_API_KEY")
    bearer_token = os.getenv("AUDIUS_BEARER_TOKEN")

    if not api_key or not bearer_token:
        raise RuntimeError("Missing AUDIUS_API_KEY or AUDIUS_BEARER_TOKEN")

    if broad:
        query = build_search_query(genres, "", artist_name)
    else:
        query = build_search_query([], song_name, artist_name)

    if not query:
        if genres:
            query = genres[0]
        else:
            return []

    client = await get_http_client()
    response = await client.get(
        "https://api.audius.co/v1/tracks/search",
        headers={
            "Authorization": f"Bearer {bearer_token}",
            "x-api-key": api_key,
        },
        params={"query": query, "limit": 15},
    )
    response.raise_for_status()
    data = response.json()

    songs = []
    for item in data.get("data", []):
        songs.append({
            "platform": "Audius",
            "title": item["title"],
            "artist": item["user"]["name"],
            "url": f"https://audius.co{item.get('permalink', '')}",
            "popularity": 0,
            "spotify_artist_id": None,
            "artist_genres": [],
            "score": 0,
        })

    return songs


async def safe_search_audius(genres=None, song_name="", artist_name="", broad=False):
    """
    Safe Audius wrapper.
    """
    try:
        return await search_audius(genres, song_name, artist_name, broad=broad)
    except httpx.HTTPStatusError as e:
        print(f"Audius search failed: {e}")
        return []
    except Exception as e:
        print(f"Audius error: {e}")
        return []


# =========================================================
# HELPERS
# =========================================================
# Utility functions used across the recommender.


def normalize_text(text):
    """
    Lowercase + normalize spacing for duplicate detection
    and fuzzy matching.
    """
    return " ".join(text.lower().strip().split())


def is_duplicate(song1, song2):
    """
    Decide whether two songs are close enough to count
    as duplicates.

    Uses fuzzy matching on title + artist.
    """
    return (
        ratio(normalize_text(song1["title"]), normalize_text(song2["title"])) > 85 and
        ratio(normalize_text(song1["artist"]), normalize_text(song2["artist"])) > 70
    )


def dedupe_songs(songs):
    """
    Remove near-duplicate songs while preserving order.
    """
    unique = []

    for song in songs:
        if not any(is_duplicate(song, existing) for existing in unique):
            unique.append(song)

    return unique


def is_exact_requested_song(song, song_name="", artist_name=""):
    """
    Detect whether a returned result is basically the same
    as the song the user originally asked for.

    We remove it so the user sees recommendations,
    not the exact seed track again.
    """
    if not song_name.strip():
        return False

    requested_title = normalize_text(song_name)
    result_title = normalize_text(song["title"])

    title_match = (
        ratio(requested_title, result_title) >= 85 or
        requested_title in result_title
    )

    if artist_name.strip():
        requested_artist = normalize_text(artist_name)
        result_artist = normalize_text(song["artist"])
        artist_match = (
            ratio(requested_artist, result_artist) >= 70 or
            requested_artist in result_artist
        )
        return title_match and artist_match

    return title_match


def remove_requested_song(songs, song_name="", artist_name=""):
    """
    Remove the exact searched song from recommendation output.
    """
    return [
        song for song in songs
        if not is_exact_requested_song(song, song_name, artist_name)
    ]


def genre_similarity_score(requested_genres, artist_genres):
    """
    Compare the user's requested genres against Spotify artist genres.

    Returns a number from 0.0 to 1.0.
    """
    requested = [g.lower().strip() for g in requested_genres if g.strip()]
    available = [g.lower().strip() for g in artist_genres if g.strip()]

    if not requested or not available:
        return 0.0

    total = 0.0

    for req in requested:
        best = 0.0
        for artist_genre in available:
            if req == artist_genre:
                best = max(best, 1.0)
            elif req in artist_genre or artist_genre in req:
                best = max(best, 0.9)
            else:
                fuzzy = ratio(req, artist_genre) / 100.0
                if fuzzy >= 0.85:
                    best = max(best, 0.85)
                elif fuzzy >= 0.70:
                    best = max(best, 0.70)
        total += best

    return total / len(requested)


def score_song(song, genres, song_name="", artist_name=""):
    """
    Final recommendation score shown to the user as "Genre Match".

    Main scoring logic:
    - Real Spotify artist genres are the strongest signal
    - If no genre metadata exists, fall back to title/artist text
    - Artist closeness gives a secondary bonus
    - Song title similarity gives a smaller bonus
    """
    combined = f"{song['title']} {song['artist']}".lower()
    score = 25

    artist_genres = song.get("artist_genres", [])
    genre_component = 0

    if genres:
        if artist_genres:
            genre_component = genre_similarity_score(genres, artist_genres) * 55
        else:
            clean_genres = [g.lower().strip() for g in genres if g.strip()]
            matched_genres = 0
            for genre in clean_genres:
                if genre in combined:
                    matched_genres += 1

            if clean_genres:
                genre_component = (matched_genres / len(clean_genres)) * 35

    score += genre_component

    if artist_name.strip():
        artist_similarity = ratio(artist_name.lower(), song["artist"].lower())

        if artist_name.lower() in combined:
            score += 15
        elif artist_similarity >= 85:
            score += 12
        elif artist_similarity >= 70:
            score += 8
        elif artist_similarity >= 55:
            score += 4

    if song_name.strip():
        title_similarity = ratio(song_name.lower(), song["title"].lower())

        if song_name.lower() in combined:
            score += 5
        elif title_similarity >= 85:
            score += 4
        elif title_similarity >= 70:
            score += 3
        elif title_similarity >= 55:
            score += 2

    # Small confidence bump if real Spotify genres exist
    if artist_genres:
        score += 5

    score = max(15, min(score, 95))
    return round(score)


def print_results(title, results, elapsed_time):
    """
    Print one result block:
    - title
    - gather time
    - up to 15 songs
    """
    print(f"\n--- {title} ---")
    print(f"Gather Time: {elapsed_time:.2f}s\n")

    if not results:
        print("No recommendations found.\n")
        return

    print(f"Returned {len(results)} results.\n")

    for i, song in enumerate(results[:15], 1):
        print(f"{i}. {song['title']} - {song['artist']} [{song['platform']}]")
        print(f"   {song['url']}")
        if song.get("artist_genres"):
            print(f"   Artist Genres: {', '.join(song['artist_genres'])}")
        print(f"   Genre Match: {song['score']}%\n")


# =========================================================
# STAGE LOGIC
# =========================================================
# These functions describe how recommendation gathering works.

async def get_similar_seed_songs(song_name="", artist_name=""):
    """
    Stage 1:
    Find tracks closely related to the exact song/artist seed.

    This creates an anchor pool before genre expansion.
    """
    spotify_seed, youtube_seed, audius_seed = await asyncio.gather(
        safe_search_spotify_exact(song_name, artist_name),
        safe_search_youtube([], song_name, artist_name, broad=False),
        safe_search_audius([], song_name, artist_name, broad=False),
    )

    seed_songs = spotify_seed + youtube_seed + audius_seed
    return dedupe_songs(seed_songs)


async def get_genre_translation_pool(genres, artist_name=""):
    """
    Stage 2:
    Search broader genre-based discovery results,
    using the artist as extra guidance when available.
    """
    spotify_results, youtube_results, audius_results = await asyncio.gather(
        safe_search_spotify_broad(genres, artist_name),
        safe_search_youtube(genres, "", artist_name, broad=True),
        safe_search_audius(genres, "", artist_name, broad=True),
    )

    return spotify_results + youtube_results + audius_results


async def fill_with_artist_results(existing_songs, genres, song_name="", artist_name="", target_count=15):
    """
    If we still do not have enough good results,
    do another broad fill pass.

    This helps ensure the final list reaches 15 songs.
    """
    if len(existing_songs) >= target_count:
        return existing_songs

    spotify_more, youtube_more, audius_more, spotify_exact = await asyncio.gather(
        safe_search_spotify_broad(genres, artist_name),
        safe_search_youtube(genres, "", artist_name, broad=True),
        safe_search_audius(genres, "", artist_name, broad=True),
        safe_search_spotify_exact(song_name, artist_name),
    )

    extra_songs = spotify_more + youtube_more + audius_more + spotify_exact
    extra_songs = remove_requested_song(extra_songs, song_name, artist_name)

    combined = dedupe_songs(existing_songs + extra_songs)

    for song in combined:
        song["score"] = score_song(song, genres, song_name, artist_name)

    return sorted(combined, key=lambda x: x["score"], reverse=True)[:target_count]


# =========================================================
# RECOMMENDER MODES
# =========================================================
# Sequential = requests grouped step by step
# Parallel   = major stages gathered concurrently where possible


async def get_recommendations_parallel(genres, song_name="", artist_name=""):
    """
    Faster mode.
    Stage-level work is done with concurrency.
    """
    seed_songs = await get_similar_seed_songs(song_name, artist_name)
    discovery_songs = await get_genre_translation_pool(genres, artist_name)

    all_songs = seed_songs + discovery_songs
    all_songs = remove_requested_song(all_songs, song_name, artist_name)
    unique = dedupe_songs(all_songs)

    for song in unique:
        song["score"] = score_song(song, genres, song_name, artist_name)

    ranked = sorted(unique, key=lambda x: x["score"], reverse=True)[:15]
    ranked = await fill_with_artist_results(ranked, genres, song_name, artist_name, 15)

    return ranked


async def get_recommendations_sequential(genres, song_name="", artist_name=""):
    """
    Slower, easier-to-follow benchmarking mode.
    Requests are done in a more step-by-step order.
    """
    spotify_seed = await safe_search_spotify_exact(song_name, artist_name)
    youtube_seed = await safe_search_youtube([], song_name, artist_name, broad=False)
    audius_seed = await safe_search_audius([], song_name, artist_name, broad=False)
    seed_songs = dedupe_songs(spotify_seed + youtube_seed + audius_seed)

    spotify_results = await safe_search_spotify_broad(genres, artist_name)
    youtube_results = await safe_search_youtube(genres, "", artist_name, broad=True)
    audius_results = await safe_search_audius(genres, "", artist_name, broad=True)
    discovery_songs = spotify_results + youtube_results + audius_results

    all_songs = seed_songs + discovery_songs
    all_songs = remove_requested_song(all_songs, song_name, artist_name)
    unique = dedupe_songs(all_songs)

    for song in unique:
        song["score"] = score_song(song, genres, song_name, artist_name)

    ranked = sorted(unique, key=lambda x: x["score"], reverse=True)[:15]
    ranked = await fill_with_artist_results(ranked, genres, song_name, artist_name, 15)

    return ranked


# =========================================================
# MAIN
# =========================================================
# Entry point:
# - ask user for input
# - normalize it
# - run both sequential and parallel modes
# - print their times and top 15 results


async def main():
    genres_input = input("Genres (comma separated): ").strip()
    song_name_raw = input("Song name: ").strip()
    artist_name_raw = input("Artist: ").strip()

    # Clean and normalize input before searching
    song_name, artist_name = await smart_normalize_query(song_name_raw, artist_name_raw)
    genres = [g.strip() for g in genres_input.split(",") if g.strip()]

    if not genres and not song_name and not artist_name:
        print("Enter at least one input.")
        return

    print("\n--- INPUT SUMMARY ---")
    print(f"Genres: {genres}")
    print(f"Original Song:   {song_name_raw or 'None'}")
    print(f"Original Artist: {artist_name_raw or 'None'}")
    print(f"Normalized Song: {song_name or 'None'}")
    print(f"Normalized Artist: {artist_name or 'None'}\n")

    # Benchmark sequential mode
    print("Running sequential (stage-based)...")
    t1 = time.perf_counter()
    sequential_results = await get_recommendations_sequential(genres, song_name, artist_name)
    t2 = time.perf_counter()
    sequential_time = t2 - t1

    # Benchmark parallel mode
    print("Running parallel (stage-based)...")
    t3 = time.perf_counter()
    parallel_results = await get_recommendations_parallel(genres, song_name, artist_name)
    t4 = time.perf_counter()
    parallel_time = t4 - t3

    print("\n--- PERFORMANCE ---")
    print(f"Sequential: {sequential_time:.2f}s")
    print(f"Parallel:   {parallel_time:.2f}s")

    print("\nGenre Match shows how strongly each result fits your requested genre direction.")
    print("85–95 = very strong genre fit")
    print("70–84 = strong genre fit")
    print("55–69 = moderate fit, but still relevant")
    print("Below 55 = broader suggestion or weaker genre alignment")
    print("Spotify-based scores are more precise when artist genre metadata is available.")
    print("The exact song you searched for is excluded from recommendations.\n")

    print_results("TOP 15 SEQUENTIAL RESULTS", sequential_results, sequential_time)
    print_results("TOP 15 PARALLEL RESULTS", parallel_results, parallel_time)


# =========================================================
# PROGRAM START / CLEANUP
# =========================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        # Make sure the shared HTTP client is closed cleanly
        try:
            asyncio.run(close_http_client())
        except Exception:
            pass