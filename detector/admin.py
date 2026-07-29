from django.contrib import admin
from django.utils.html import format_html
from .models import Detection

@admin.register(Detection)
class DetectionAdmin(admin.ModelAdmin):
    # Columns to display in the list view
    list_display = ('id', 'display_thumbnail', 'username', 'component_name', 'confidence_score', 'uploaded_at', 'has_pdf')
    
    # Filters on the right sidebar
    list_filter = ('component_name', 'uploaded_at', 'username')
    
    # Search functionality
    search_fields = ('username', 'component_name', 'id')
    
    # Read-only fields
    readonly_fields = ('uploaded_at', 'display_full_image')

    def display_thumbnail(self, obj):
        """Shows a small 50px preview in the list."""
        if obj.image:
            # FIXED: Added the obj.image.url as an argument
            return format_html('<img src="{0}" style="width: 50px; height: 50px; border-radius: 8px; object-fit: cover;" />', obj.image.url)
        return "No Image"
    display_thumbnail.short_description = 'Preview'

    def display_full_image(self, obj):
        """Shows a large preview when viewing a specific record."""
        if obj.image:
            # FIXED: Added the obj.image.url as an argument
            return format_html('<img src="{0}" style="max-width: 400px; border-radius: 12px;" />', obj.image.url)
        return "No Image"
    display_full_image.short_description = 'Full Scan'

    def has_pdf(self, obj):
        """Shows a status indicator if a PDF exists."""
        if obj.pdf_report:
            # FIXED: Wrapped the string in format_html properly
            return format_html('<span style="color: #4ade80; font-weight: bold;">{}</span>', "✔ Yes")
        return format_html('<span style="color: #94a3b8;">{}</span>', "-")
    has_pdf.short_description = 'Report'
    
    
from django.contrib import admin
from django.utils.html import format_html
from .models import Report

@admin.register(Report)
class ReportAdmin(admin.ModelAdmin):
    # 1. Columns to display in the list
    list_display = ('id', 'username', 'get_component', 'generated_at', 'view_pdf_link')
    
    # 2. Filtering and Searching
    list_filter = ('username', 'generated_at')
    search_fields = ('username', 'detection__component_name', 'id')
    
    # 3. Read-only fields to maintain archive integrity
    readonly_fields = ('detection', 'username', 'pdf_file', 'generated_at')

    # --- CUSTOM HELPER METHODS ---

    def get_component(self, obj):
        """Retrieves the component name from the linked Detection model."""
        if obj.detection and obj.detection.component_name:
            return obj.detection.component_name
        return "Unknown"
    get_component.short_description = 'Detected Component'

    def view_pdf_link(self, obj):
        """Creates a clickable button to view the PDF directly from the list."""
        if obj.pdf_file:
            return format_html(
                '<a href="{0}" target="_blank" style="background: #2563eb; color: white; padding: 5px 12px; border-radius: 4px; text-decoration: none; font-weight: bold; font-size: 10px;">VIEW PDF</a>',
                obj.pdf_file.url
            )
        return format_html('<span style="color: #94a3b8;">No File</span>')
    view_pdf_link.short_description = 'Actions'

    # Optimization: Pre-fetch detection data to avoid multiple DB hits
    def get_queryset(self, request):
        return super().get_queryset(request).select_related('detection')