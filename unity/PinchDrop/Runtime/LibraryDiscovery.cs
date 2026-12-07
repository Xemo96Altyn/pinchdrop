using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;

namespace PinchDrop.Quest
{
    /// <summary>
    /// Finds the library server on the LAN by UDP broadcast, so a fresh install needs no config edit.
    /// The server answers with its HTTP port; the URL is the address the reply came from.
    /// </summary>
    public static class LibraryDiscovery
    {
        public const int Port = 47831;
        static readonly int[] Ports = { Port, 47832 };
        const string Request = "PINCHDROP_DISCOVER_V1";
        const string ReplyPrefix = "PINCHDROP_LIBRARY_V1 ";

        static IEnumerable<IPAddress> Broadcasts()
        {
            yield return IPAddress.Broadcast;
            foreach (var ni in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (ni.OperationalStatus != OperationalStatus.Up ||
                    ni.NetworkInterfaceType == NetworkInterfaceType.Loopback) continue;
                foreach (var ua in ni.GetIPProperties().UnicastAddresses)
                {
                    if (ua.Address.AddressFamily != AddressFamily.InterNetwork || ua.IPv4Mask == null)
                        continue;
                    byte[] ip = ua.Address.GetAddressBytes();
                    byte[] mask = ua.IPv4Mask.GetAddressBytes();
                    var broadcast = new byte[4];
                    for (int i = 0; i < 4; i++) broadcast[i] = (byte)(ip[i] | ~mask[i]);
                    yield return new IPAddress(broadcast);
                }
            }
        }

        /// <summary>Blocking: call from a worker thread. Returns null when no server answers.</summary>
        public static string Find(int timeoutMs)
        {
            try
            {
                using (var udp = new UdpClient(AddressFamily.InterNetwork))
                {
                    udp.EnableBroadcast = true;
                    byte[] request = Encoding.ASCII.GetBytes(Request);
                    foreach (var broadcast in Broadcasts())
                    {
                        foreach (int port in Ports)
                        {
                            try { udp.Send(request, request.Length, new IPEndPoint(broadcast, port)); }
                            catch (SocketException) { }
                        }
                    }

                    var from = new IPEndPoint(IPAddress.Any, 0);
                    var elapsed = Stopwatch.StartNew();
                    while (elapsed.ElapsedMilliseconds < timeoutMs)
                    {
                        udp.Client.ReceiveTimeout = (int)Math.Max(1, timeoutMs - elapsed.ElapsedMilliseconds);
                        string reply = Encoding.ASCII.GetString(udp.Receive(ref from));
                        if (reply.StartsWith(ReplyPrefix, StringComparison.Ordinal) &&
                            int.TryParse(reply.Substring(ReplyPrefix.Length).Trim(), out int httpPort) &&
                            httpPort > 0 && httpPort <= 65535)
                            return $"http://{from.Address}:{httpPort}";
                    }
                    return null;
                }
            }
            catch (Exception)
            {
                return null;
            }
        }
    }
}
