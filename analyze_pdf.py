import fitz
doc = fitz.open('my_book.pdf')
print(f'Pages: {doc.page_count}')
for i in range(min(3, doc.page_count)):
    page = doc[i]
    print(f'Page {i+1}: {page.rect.width:.0f}x{page.rect.height:.0f}')
    blocks = page.get_text('dict')['blocks']
    print(f'  Blocks: {len(blocks)}')
    for j, block in enumerate(blocks[:5]):
        if 'lines' in block:
            print(f'  Block {j}: bbox={block["bbox"]}, lines={len(block["lines"])}')
        else:
            print(f'  Block {j}: bbox={block["bbox"]}, type=image')
doc.close()