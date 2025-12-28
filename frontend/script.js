async function checkFact() {
    const textarea = document.getElementById("claim");
    const resultDiv = document.getElementById("result");
    const btn = document.getElementById("checkBtn");

    const claim = textarea.value.trim();

    if (!claim) {
        resultDiv.textContent = "Please enter a claim.";
        return;
    }

    // Loading state
    btn.disabled = true;
    btn.textContent = "Verifying…";
    resultDiv.innerHTML = `
        <div style="color:#94a3b8; text-align:center;">
            Analyzing evidence…
        </div>
    `;

    try {
        const response = await fetch(
            "https://interlacustrine-candace-pleasedly.ngrok-free.dev/webhook/factcheck",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ text: claim })
            }
        );

        if (!response.ok) {
            throw new Error("Request failed");
        }

        const data = await response.json();

        const verdict = data.verdict || "INSUFFICIENT";

        // Sources rendering
        let sourcesHtml = `
            <div style="color:#64748b">
                No sources available.
            </div>
        `;

        if (data.sources && data.sources.length > 0) {
            sourcesHtml = data.sources
                .map(
                    url => `
                        <a class="source-link" href="${url}" target="_blank">
                            ${url}
                        </a>
                    `
                )
                .join("");
        }

        // Final output
        resultDiv.innerHTML = `
            <div class="verdict-badge ${verdict}">
                ${verdict}
            </div>

            <div class="section">
                <div class="section-title">Claim</div>
                <div>${data.claim}</div>
            </div>

            <div class="section">
                <div class="section-title">Explanation</div>
                <div>${data.explanation}</div>
            </div>

            <div class="section">
                <div class="section-title">Sources</div>
                ${sourcesHtml}
            </div>
        `;

    } catch (err) {
        resultDiv.innerHTML = `
            <div style="color:#f87171; text-align:center;">
                <strong>Connection Error</strong><br>
                Could not reach the fact-checking engine.
            </div>
        `;
    } finally {
        btn.disabled = false;
        btn.textContent = "Verify Claim";
    }
}
