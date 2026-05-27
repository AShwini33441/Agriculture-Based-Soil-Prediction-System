from pypdf import PdfReader, PdfWriter

def edit_pdf(input_path, output_path):
    """Edit a PDF by removing, rotating, or merging pages."""
    reader = PdfReader(input_path)
    writer = PdfWriter()
    
    # Copy all pages (modify as needed)
    for page in reader.pages:
        # Example: rotate page 90 degrees
        # page.rotate(90)
        writer.add_page(page)
    
    # Save the edited PDF
    with open(output_path, "wb") as f:
        writer.write(f)
    
    print(f"PDF saved to {output_path}")

# Remove specific pages
def remove_pages(input_path, output_path, pages_to_remove):
    reader = PdfReader(input_path)
    writer = PdfWriter()
    
    for i, page in enumerate(reader.pages):
        if i + 1 not in pages_to_remove:  # pages are 1-indexed
            writer.add_page(page)
    
    with open(output_path, "wb") as f:
        writer.write(f)