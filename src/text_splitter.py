import re


def split_text(documents, chunk_size=100, overlap=15):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    chunks = []

    # Support direct string input.
    if isinstance(documents, str):

        documents = [{
            "content": documents,
            "source": "unknown",
            "page": None
        }]

    for document in documents:

        if isinstance(document, dict):

            text = document.get("content", "").strip()
            source = document.get("source", "unknown")
            page = document.get("page")

        else:

            raise TypeError(
                "Each document must be a dictionary"
            )

        if not text:
            continue

        # Identify Markdown headings.
        lines = text.splitlines()

        sections = []
        current_heading = ""
        current_content = []

        for line in lines:

            heading_match = re.match(
                r"^\s{0,3}#{1,6}\s+(.+)$",
                line
            )

            if heading_match:

                if current_heading or current_content:

                    sections.append((
                        current_heading,
                        "\n".join(
                            current_content
                        ).strip()
                    ))

                current_heading = (
                    heading_match.group(1).strip()
                )

                current_content = []

            else:

                current_content.append(line)

        if current_heading or current_content:

            sections.append((
                current_heading,
                "\n".join(current_content).strip()
            ))

        if not sections:
            sections = [("", text)]

        # Process each section independently.
        for heading, content in sections:

            if not heading and not content.strip():
                continue

            paragraphs = re.split(
                r"\n\s*\n",
                content.strip()
            ) if content.strip() else []

            section_text = []

            if heading:
                section_text.append(heading)

            section_text.extend(
                paragraph.strip()
                for paragraph in paragraphs
                if paragraph.strip()
            )

            combined_text = "\n".join(section_text)

            words = combined_text.split()

            start = 0

            while start < len(words):

                end = min(
                    start + chunk_size,
                    len(words)
                )

                chunk_content = " ".join(
                    words[start:end]
                )

                chunks.append({
                    "content": chunk_content,
                    "source": source,
                    "page": page
                })

                if end >= len(words):
                    break

                start = end - overlap

    return chunks