
    
    
from django.db import models

class Detection(models.Model):
    user_id = models.IntegerField()
    username = models.CharField(max_length=100)
    image = models.ImageField(upload_to='uploads/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    result = models.JSONField(null=True, blank=True)
    
    # NEW FIELDS FOR PATTERNS
    component_name = models.CharField(max_length=100, null=True, blank=True)
    confidence_score = models.FloatField(null=True, blank=True)
    pdf_report = models.FileField(upload_to='reports/', null=True, blank=True)

    def __str__(self):
        return f"{self.component_name} - {self.id}"
    

class Report(models.Model):
    """ The Dedicated PDF Archive Table """
    # Linked to Detection (Scan)
    detection = models.OneToOneField(Detection, on_delete=models.CASCADE, related_name='report')
    
    # Linked to User (for easy pattern filtering)
    username = models.CharField(max_length=100) 
    
    pdf_file = models.FileField(upload_to='reports_archive/')
    generated_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"PDF Report for {self.username} (Scan ID: {self.detection.id})"