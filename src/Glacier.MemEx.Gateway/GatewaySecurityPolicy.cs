using System.Net;
using System.Security.Cryptography;
using System.Text;

namespace Glacier.MemEx.Gateway;

/// <summary>
/// Centralized bind, authentication, and CORS security policy for <c>Glacier.MemEx.Gateway</c>.
/// Enforces loopback-only defaults and fails closed when bound to a non-loopback interface
/// without an API key (unless explicitly overridden).
/// </summary>
public static class GatewaySecurityPolicy
{
    public const string DefaultListenHost = "127.0.0.1";
    public const string ApiKeyEnvVar = "GLACIER_MEMEX_API_KEY";

    public static bool TryResolveBindAddress(
        string? host,
        out IPAddress? address,
        out bool listenAnyIp,
        out string? error)
    {
        address = null;
        listenAnyIp = false;
        error = null;

        if (string.IsNullOrWhiteSpace(host))
        {
            error = "Host must not be empty.";
            return false;
        }

        string trimmed = host.Trim();
        if (trimmed is "0.0.0.0" or "*")
        {
            address = IPAddress.Any;
            listenAnyIp = true;
            return true;
        }

        if (trimmed == "::")
        {
            address = IPAddress.IPv6Any;
            listenAnyIp = true;
            return true;
        }

        if (string.Equals(trimmed, "localhost", StringComparison.OrdinalIgnoreCase))
        {
            address = IPAddress.Loopback;
            return true;
        }

        if (IPAddress.TryParse(trimmed, out IPAddress? parsed))
        {
            address = parsed;
            return true;
        }

        error = $"Invalid listen host '{trimmed}'. Expected an IP address, 'localhost', '0.0.0.0', '::', or '*'.";
        return false;
    }

    public static bool IsLoopbackBind(IPAddress address, bool listenAnyIp)
    {
        if (listenAnyIp)
            return false;

        if (IPAddress.IsLoopback(address))
            return true;

        if (address.IsIPv4MappedToIPv6 && IPAddress.IsLoopback(address.MapToIPv4()))
            return true;

        return false;
    }

    public static string? ValidateStartupSecurity(
        IPAddress bindAddress,
        bool listenAnyIp,
        string? apiKey,
        bool allowUnauthenticatedLan)
    {
        if (IsLoopbackBind(bindAddress, listenAnyIp))
            return null;

        if (!string.IsNullOrWhiteSpace(apiKey))
            return null;

        if (allowUnauthenticatedLan)
            return null;

        return $"Refusing to bind non-loopback address '{bindAddress}' without authentication. " +
               $"Pass --api-key <key>, set {ApiKeyEnvVar}, bind to {DefaultListenHost}, " +
               "or explicitly pass --allow-unauthenticated-lan.";
    }

    public static bool VerifyBearerOrApiKey(
        string? authorizationHeader,
        string? apiKeyHeader,
        string? expectedApiKey)
    {
        if (string.IsNullOrEmpty(expectedApiKey))
            return true;

        string? candidate = null;
        if (!string.IsNullOrWhiteSpace(authorizationHeader))
        {
            const string bearerPrefix = "Bearer ";
            string trimmedAuth = authorizationHeader.Trim();
            if (trimmedAuth.StartsWith(bearerPrefix, StringComparison.OrdinalIgnoreCase))
            {
                candidate = trimmedAuth[bearerPrefix.Length..].Trim();
            }
        }

        if (string.IsNullOrEmpty(candidate) && !string.IsNullOrWhiteSpace(apiKeyHeader))
        {
            candidate = apiKeyHeader.Trim();
        }

        if (string.IsNullOrEmpty(candidate))
            return false;

        Span<byte> expectedHash = stackalloc byte[SHA256.HashSizeInBytes];
        Span<byte> candidateHash = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(Encoding.UTF8.GetBytes(expectedApiKey), expectedHash);
        SHA256.HashData(Encoding.UTF8.GetBytes(candidate), candidateHash);
        return CryptographicOperations.FixedTimeEquals(expectedHash, candidateHash);
    }

    public static string? ResolveAllowedCorsOrigin(
        string? requestOrigin,
        IReadOnlyCollection<string>? explicitAllowedOrigins)
    {
        if (string.IsNullOrWhiteSpace(requestOrigin))
            return null;

        string trimmedOrigin = requestOrigin.Trim();
        if (explicitAllowedOrigins is { Count: > 0 })
        {
            foreach (string allowed in explicitAllowedOrigins)
            {
                if (string.Equals(allowed.Trim(), trimmedOrigin, StringComparison.OrdinalIgnoreCase))
                    return trimmedOrigin;
            }
            return null;
        }

        if (!Uri.TryCreate(trimmedOrigin, UriKind.Absolute, out Uri? uri))
            return null;

        if (uri.Scheme is not ("http" or "https"))
            return null;

        if (string.Equals(uri.Host, "localhost", StringComparison.OrdinalIgnoreCase))
            return trimmedOrigin;

        if (IPAddress.TryParse(uri.Host.Trim('[', ']'), out IPAddress? ip) && IsLoopbackBind(ip, listenAnyIp: false))
            return trimmedOrigin;

        return null;
    }
}
