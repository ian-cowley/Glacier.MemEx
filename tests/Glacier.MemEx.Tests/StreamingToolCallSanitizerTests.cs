namespace Glacier.MemEx.Tests;

using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using Glacier.MemEx;
using Xunit;

public sealed class StreamingToolCallSanitizerTests
{
    [Fact]
    public void StripThinkBlocks_RemovesBothClosedAndPromptInjectedUnclosedThinkPrefixes()
    {
        string closed = "<think>internal thoughts</think>\nFinal answer.";
        Assert.Equal("Final answer.", StreamingToolCallSanitizer.StripThinkBlocks(closed));

        string promptInjected = "step 1 reasoning\nstep 2 reasoning\n</think>\nConcise response.";
        Assert.Equal("Concise response.", StreamingToolCallSanitizer.StripThinkBlocks(promptInjected));
    }

    [Fact]
    public void ExtractXmlToolCalls_And_Strip_HandlesQwen4XmlAndQwen3JsonFallback()
    {
        string qwen4 = """
            Sure, checking now.
            <tool_call>
            <function=read_file>
            <parameter=path>
            src/Program.cs
            </parameter>
            <parameter=limit>
            100
            </parameter>
            </function>
            </tool_call>
            """;

        var names = new List<string>();
        var args = new StringBuilder();
        StreamingToolCallSanitizer.ExtractXmlToolCalls(qwen4, names, args);

        Assert.Single(names);
        Assert.Equal("read_file", names[0]);
        Assert.Contains("path=src/Program.cs", args.ToString());
        Assert.Contains("limit=100", args.ToString());
        Assert.Equal("Sure, checking now.", StreamingToolCallSanitizer.StripReasoningAndToolCallXml(qwen4));

        string qwen3 = "<tool_call>{\"name\":\"shell_exec\",\"arguments\":{\"cmd\":\"dir\"}}</tool_call>";
        var names3 = new List<string>();
        var args3 = new StringBuilder();
        StreamingToolCallSanitizer.ExtractXmlToolCalls(qwen3, names3, args3);
        Assert.Equal(["shell_exec"], names3);
        Assert.Contains("\"cmd\":\"dir\"", args3.ToString());
        Assert.Equal(string.Empty, StreamingToolCallSanitizer.StripReasoningAndToolCallXml(qwen3));
    }

    [Fact]
    public void PartialTagSuffixLen_DetectsSplitTagPrefixes()
    {
        Assert.Equal(0, StreamingToolCallSanitizer.PartialTagSuffixLen("hello world", "<tool_call>"));
        Assert.Equal(1, StreamingToolCallSanitizer.PartialTagSuffixLen("hello <", "<tool_call>"));
        Assert.Equal(5, StreamingToolCallSanitizer.PartialTagSuffixLen("hello <tool", "<tool_call>"));
        Assert.Equal(10, StreamingToolCallSanitizer.PartialTagSuffixLen("hello <tool_call", "<tool_call>"));
        Assert.Equal(0, StreamingToolCallSanitizer.PartialTagSuffixLen("hello <tool_call>", "<tool_call>"));
    }

    [Fact]
    public void SanitizeLoneSurrogates_PreservesValidRfc8259SurrogatePairsAndRepairsUnpairedSurrogates()
    {
        string validPair = "{\"emoji\":\"\\uD83D\\uDE00\",\"rocket\":\"\\uD83D\\uDE80\"}";
        string sanitizedValid = StreamingToolCallSanitizer.SanitizeLoneSurrogates(validPair);
        Assert.Equal(validPair, sanitizedValid);
        using (var doc = JsonDocument.Parse(sanitizedValid))
        {
            Assert.Equal("😀", doc.RootElement.GetProperty("emoji").GetString());
            Assert.Equal("🚀", doc.RootElement.GetProperty("rocket").GetString());
        }

        string unpaired = "{\"bad\":\"\\uD83D\",\"badLow\":\"\\uDE00\",\"ok\":\"\\uD83D\\uDE00\",\"escaped\":\"\\\\uD83D\"}";
        string repaired = StreamingToolCallSanitizer.SanitizeLoneSurrogates(unpaired);
        using (var doc = JsonDocument.Parse(repaired))
        {
            Assert.Equal("\uFFFD", doc.RootElement.GetProperty("bad").GetString());
            Assert.Equal("\uFFFD", doc.RootElement.GetProperty("badLow").GetString());
            Assert.Equal("😀", doc.RootElement.GetProperty("ok").GetString());
            Assert.Equal("\\uD83D", doc.RootElement.GetProperty("escaped").GetString());
        }
    }
}
